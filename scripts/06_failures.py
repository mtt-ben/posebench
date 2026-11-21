"""Étape 6 : galerie de 12 échecs typiques sur C3VD, matches dessinés -> results/figures/c3vd_failures.png.

Aucune paire n'a vraiment « échoué » (pas de pose du tout) : un échec = erreur de pose > fail_deg.
Deux familles, 6 paires chacune (réglages : section figures.gallery de configs/default.yaml) :
- colonne de gauche, « SIFT seul rate » : SIFT > fail_deg alors que les 3 méthodes profondes sont
  sous ok_deg ; 2 paires par niveau tirées au hasard (graine fixe) ; matches de SIFT dessinés ;
- colonne de droite, « toutes les méthodes ratent » : les 4 méthodes > fail_deg ; les 6 paires dont
  la meilleure méthode a la plus grande erreur ; matches de RoMa dessinés.
Couleur d'un match : vert s'il est à moins de epipolar_px de sa ligne épipolaire calculée avec la
VÉRITÉ TERRAIN, rouge sinon. Attention : si la vérité terrain est fausse, de bons matches sont rouges.
La liste des paires et des erreurs des 4 méthodes est écrite dans results/tables/c3vd_failures.csv.

Les matches sont relus dans le cache (dossier donné par la colonne `settings` de poses.csv) :
aucun réseau n'est relancé. Usage : python scripts/06_failures.py [--lang en]
(en : textes en anglais -> results/figures/en/c3vd_failures.png et results/tables/en/c3vd_failures.csv)
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.geometry import epipolar_distance_px
from posebench.loading import load_pair, read_pairs
from posebench.plotting import LANGS, MUTED, apply_style, label, lang_dir, level_label, match_canvas, methods, num

DEEP = ["roma", "loftr", "sp_lightglue"]
SIFT_ONLY, ALL_FAIL = "sift_only", "all_methods"  # les deux familles de la galerie

# textes de la figure et noms des familles (colonne `family` du CSV), en français et en anglais
TEXT = {
    "fr": dict(family={SIFT_ONLY: "SIFT seul rate", ALL_FAIL: "toutes les méthodes ratent"},
               subtitle="{label} : {n} matches, {inl} inliers, {green:.0f} % verts  ·  erreur ",
               col_left="SIFT seul rate (matches SIFT)", col_right="Toutes les méthodes ratent (matches RoMa)",
               legend="vert = match à < {px} px de sa ligne épipolaire calculée avec la vérité terrain ; "
                      "rouge = sinon ; erreur = erreur de pose (°)"),
    "en": dict(family={SIFT_ONLY: "only SIFT fails", ALL_FAIL: "all methods fail"},
               subtitle="{label}: {n} matches, {inl} inliers, {green:.0f} % green  ·  error ",
               col_left="Only SIFT fails (SIFT matches)", col_right="All methods fail (RoMa matches)",
               legend="green = match < {px} px from its epipolar line computed with the ground truth; "
                      "red = otherwise; error = pose error (°)"),
}


def select_pairs(poses, cfg):
    g = cfg["figures"]["gallery"]
    c3vd = poses[poses["dataset"] == "c3vd"]
    err = c3vd.pivot(index="pair_id", columns="method", values="pose_error_deg")
    level = c3vd.drop_duplicates("pair_id").set_index("pair_id")["level"]
    sift_only = err[(err["sift"] > g["fail_deg"]) & (err[DEEP].max(axis=1) < g["ok_deg"])].copy()
    sift_only["level"] = level
    per_level = g["n_sift_only"] // len(cfg["pairs"]["levels"])
    chosen_a = pd.concat([sift_only[sift_only["level"] == lv].sort_index().sample(
        n=min(per_level, int((sift_only["level"] == lv).sum())), random_state=cfg["seed"])
        for lv in cfg["pairs"]["levels"]])
    all_fail = err[err.min(axis=1) > g["fail_deg"]].copy()
    chosen_b = all_fail.assign(best=all_fail.min(axis=1)).sort_values("best", ascending=False).head(g["n_all_methods"])
    return ([(pid, "sift", SIFT_ONLY) for pid in chosen_a.index]
            + [(pid, "roma", ALL_FAIL) for pid in chosen_b.index]), len(sift_only), len(all_fail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, default="fr", help="langue des textes (en -> dossiers en/)")
    lang = parser.parse_args().lang
    txt = TEXT[lang]
    cfg = load_config()
    g = cfg["figures"]["gallery"]
    apply_style()
    poses = pd.read_csv(REPO_ROOT / cfg["outputs"]["poses_csv"])
    pairs = read_pairs(cfg, "c3vd").set_index("pair_id")
    chosen, n_a, n_b = select_pairs(poses, cfg)
    print(f"C3VD : {n_a} paires où seul SIFT rate, {n_b} paires où les 4 méthodes ratent (> {g['fail_deg']}°)")

    c3vd = poses[poses["dataset"] == "c3vd"].set_index(["pair_id", "method"])
    n_rows = max(g["n_sift_only"], g["n_all_methods"])
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4.1 * n_rows))
    for ax in axes.ravel():
        ax.axis("off")
    rows = []
    for k, (pid, method, family) in enumerate(chosen):
        col, r = (0, k) if family == SIFT_ONLY else (1, k - g["n_sift_only"])
        row = pairs.loc[pid]
        data = load_pair({**row.to_dict(), "pair_id": pid}, cfg)
        res = c3vd.loc[(pid, method)]
        cache = REPO_ROOT / cfg["outputs"]["matches_dir"] / f"{method}-{res['settings']}" / f"{pid}.npz"
        with np.load(cache) as m:
            pts1, pts2 = m["pts1"], m["pts2"]
        d = epipolar_distance_px(pts1, pts2, data["K1"], data["K2"], data["R_gt"], data["t_gt"])
        good = d < g["epipolar_px"]
        canvas = match_canvas(data["img1"], data["img2"], pts1, pts2, good, g["max_drawn"], cfg["seed"])
        axes[r, col].imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        errs = {mm: c3vd.loc[(pid, mm), "pose_error_deg"] for mm in methods(cfg)}
        lvl = level_label(cfg, row["level"], lang)
        axes[r, col].set_title(
            f"{row['scene']} {pid.split('/')[-1].replace('_', ' / ')}  ·  {lvl}, {num(row['baseline'], 1, lang)} mm, "
            f"rotation {num(row['rotation_deg'], 1, lang)}°\n"
            + txt["subtitle"].format(label=label(cfg, method), n=len(pts1), inl=res["n_inliers"],
                                     green=100 * good.mean())
            + ", ".join(f"{label(cfg, mm)} {errs[mm]:.0f}°" for mm in errs),
            fontsize=11, loc="left")
        rows.append({"family": txt["family"][family], "pair_id": pid, "drawn_method": method, "level": row["level"],
                     "baseline_mm": row["baseline"], "rotation_deg": row["rotation_deg"], "overlap": row["overlap"],
                     "n_matches": len(pts1), "n_inliers": res["n_inliers"], "frac_epipolar_ok": good.mean(),
                     **{f"err_{mm}": errs[mm] for mm in errs},
                     **{f"err_t_{mm}": c3vd.loc[(pid, mm), "err_t_deg"] for mm in errs}})
    fig.text(0.25, 1.0, txt["col_left"], ha="center", fontsize=16, fontweight="bold")
    fig.text(0.75, 1.0, txt["col_right"], ha="center", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.993, txt["legend"].format(px=num(g["epipolar_px"], 0, lang)), ha="center", fontsize=12,
             color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig_dir = lang_dir(REPO_ROOT / cfg["outputs"]["figures_dir"], lang)
    table_dir = lang_dir(REPO_ROOT / cfg["outputs"]["tables_dir"], lang)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "c3vd_failures.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(table_dir / "c3vd_failures.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.drop(columns=[c for c in table.columns if c.startswith("err_t_")]).round(2).to_string(index=False))
    print(f"-> {out.relative_to(REPO_ROOT)}, {(table_dir / 'c3vd_failures.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
