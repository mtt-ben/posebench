"""Étape 7 : rassemble tout ce qu'il faut pour faire les slides -> results/slides_kit.zip.

Contenu : docs/oral.md et docs/oral_en.md (plan, messages, questions ; FR et EN), les figures de résultats, des figures de contrôle
(dessins de matches, correction du fisheye), deux images d'exemple (ETH3D, C3VD brute), un schéma du
pipeline généré avec les réglages de configs/default.yaml, les tableaux (CSV + LaTeX) et un LISEZMOI.txt
qui dit quel fichier va sur quelle slide. Les données brutes sont seulement LUES (copie réduite).

Avant : 04_metrics.py, 05_figures.py, 06_failures.py, checks/matchers_check.py, checks/c3vd_check.py,
checks/c3vd_drift_check.py. Usage : python scripts/07_slides_kit.py

Version anglaise : python scripts/07_slides_kit.py --lang en -> results/slides_kit_en.zip (tout en anglais :
oral_en.md, figures, tableaux, noms de dossiers, README.txt). Avant, refaire les versions anglaises :
  python scripts/01_make_pairs.py --plot-only --lang en
  python scripts/04_metrics.py --lang en
  python scripts/checks/c3vd_drift_check.py --lang en
  python scripts/05_figures.py --lang en
  python scripts/06_failures.py --lang en
  python scripts/checks/matchers_check.py --lang en      (GPU, ~1 min)
  python scripts/checks/c3vd_check.py --lang en
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from posebench.config import REPO_ROOT, load_config
from posebench.datasets import eth3d
from posebench.loading import read_pairs
from posebench.plotting import INK, LANGS, MUTED, apply_style, color, label, lang_dir, methods

FIG = REPO_ROOT / "results" / "figures"
TABLES = REPO_ROOT / "results" / "tables"

# noms des dossiers et fichiers du kit, par langue
KIT = {
    "fr": dict(zip="slides_kit.zip", results="1_figures_resultats", methods="2_figures_methodes",
               examples="3_images_exemple", tables="4_tableaux", readme="LISEZMOI.txt",
               example_prefix="exemple", raw_suffix="brute", oral=["oral.md", "oral_en.md"]),
    "en": dict(zip="slides_kit_en.zip", results="1_result_figures", methods="2_method_figures",
               examples="3_example_images", tables="4_tables", readme="README.txt",
               example_prefix="example", raw_suffix="raw", oral=["oral_en.md"]),
}


def kit_files(lang):
    """(fichier source, dossier dans le zip) ; tous obligatoires. Version anglaise : sous-dossiers en/."""
    k = KIT[lang]
    fig, checks, tables = lang_dir(FIG, lang), lang_dir(FIG / "checks", lang), lang_dir(TABLES, lang)
    return [
        *[(REPO_ROOT / "docs" / f, ".") for f in k["oral"]],
        *[(fig / f, k["results"]) for f in
          ["auc_curves.png", "auc_curves_eth3d.png", "auc_curves_c3vd.png", "domain_gap.png", "auc_by_level.png", "c3vd_failures.png",
           "c3vd_error_vs_baseline.png", "c3vd_robustness.png", "pairs_histograms.png"]],
        *[(checks / f"matches_{m}_{ds}.png", k["methods"])
          for ds in ["c3vd", "eth3d"] for m in ["sift", "sp_lightglue", "loftr", "roma"]],
        (checks / "c3vd_undistort_0035.png", k["methods"]),
        # domain_gap.csv : chiffres seuls (noms de colonnes en anglais), commun aux deux langues
        (TABLES / "domain_gap.csv", k["tables"]),
        *[(tables / f, k["tables"]) for f in
          ["final_table.csv", "final_table.tex", "domain_gap.tex", "c3vd_drift_check.csv", "c3vd_failures.csv"]],
    ]


# textes du schéma du pipeline, en français et en anglais
PIPELINE_TEXT = {
    "fr": dict(pair=("Paire d'images\n+ calibration K", "image réduite à\n{px} px (K aussi)"),
               essential=("Matrice essentielle\n+ RANSAC", "{method}, seuil {thr} px"),
               recover=("recoverPose\n→ R et t estimés", "OpenCV"),
               compare=("Comparaison à la\nvérité terrain", "erreurs en degrés\n→ AUC @5/10/20°"),
               only="seule étape qui change",
               footer="Mêmes réglages pour toutes les méthodes : même image, au plus {n} matches, "
                      "même RANSAC, même vérité terrain ; poids publiés, aucun réentraînement"),
    "en": dict(pair=("Image pair\n+ calibration K", "image resized to\n{px} px (K too)"),
               essential=("Essential matrix\n+ RANSAC", "{method}, threshold {thr} px"),
               recover=("recoverPose\n→ R and t", "OpenCV\n(estimated pose)"),
               compare=("Comparison with\nground truth", "errors in degrees\n→ AUC @5/10/20°"),
               only="only step that changes",
               footer="Same settings for all methods: same image, at most {n} matches, "
                      "same RANSAC, same ground truth; published weights, no retraining"),
}


def pipeline_figure(cfg, out, lang="fr"):
    """Schéma du pipeline (slide 4) : 5 étapes, seule la 2e change ; réglages lus dans la config."""
    apply_style()
    txt = PIPELINE_TEXT[lang]
    fig, ax = plt.subplots(figsize=(16.2, 4.6))
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    r = cfg["ransac"]
    boxes = [
        (txt["pair"][0], txt["pair"][1].format(px=cfg["image"]["long_side"])),
        ("Matcher", None),
        (txt["essential"][0], txt["essential"][1].format(method=r["method"].replace("USAC_", ""),
                                                         thr=f"{r['threshold_px']:g}")),
        txt["recover"],
        txt["compare"],
    ]
    w, h, gap, y = 2.75, 2.2, 0.45, 1.6
    for i, (title, sub) in enumerate(boxes):
        x = 0.25 + i * (w + gap)
        is_matcher = i == 1
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#eef4fc" if is_matcher else "#f6f5f2",
                                    ec="#2a78d6" if is_matcher else MUTED, lw=2.4 if is_matcher else 1.2))
        if is_matcher:
            ax.text(x + w / 2, y + h - 0.32, "Matcher", ha="center", va="center", fontsize=15, fontweight="bold")
            for k, m in enumerate(methods(cfg)):
                yy = y + h - 0.8 - k * 0.36
                ax.add_patch(plt.Rectangle((x + 0.35, yy - 0.1), 0.2, 0.2, color=color(cfg, m)))
                ax.text(x + 0.7, yy, label(cfg, m), va="center", fontsize=12.5)
        else:
            ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=13, fontweight="bold")
            ax.text(x + w / 2, y + h * 0.2, sub, ha="center", va="center", fontsize=11, color=MUTED)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, y + h / 2), xytext=(x + w + 0.05, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.text(0.25 + w + gap + w / 2, y - 0.3, txt["only"], ha="center", fontsize=12,
            color="#2a78d6", fontweight="bold")
    ax.text(8.1, 0.55, txt["footer"].format(n=cfg["matching"]["max_matches"]), ha="center", fontsize=12, color=INK)
    fig.savefig(out, dpi=cfg["figures"]["dpi"])
    plt.close(fig)


def example_images(cfg, out_dir, lang="fr"):
    """Une image ETH3D (1re paire du CSV, réduite) et l'image C3VD brute de la figure de correction."""
    k = KIT[lang]
    row = read_pairs(cfg, "eth3d").iloc[0]
    scene = {str(Path(i["path"]).relative_to(REPO_ROOT)): i
             for i in eth3d.load_scene(REPO_ROOT / cfg["eth3d"]["raw_dir"] / row["scene"])}
    img, _ = eth3d.load_image_resized(scene[row["image1"]], cfg["image"]["long_side"])
    name_eth = f"{k['example_prefix']}_eth3d_{row['scene']}_{Path(row['image1']).stem}.jpg"
    cv2.imwrite(str(out_dir / name_eth), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    raw = REPO_ROOT / cfg["c3vd"]["raw_dir"] / "trans_t2_a" / "0035_color.png"
    img = cv2.imread(str(raw), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(raw)
    cv2.imwrite(str(out_dir / f"{k['example_prefix']}_c3vd_trans_t2_a_0035_{k['raw_suffix']}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    return name_eth


README = """KIT POUR LES SLIDES — oral du mercredi 25 novembre 2026 (PDF sur Moodle avant 9 h)
Généré par scripts/07_slides_kit.py. Le plan complet, les messages et les 10 questions du jury
sont dans oral.md (à lire en premier ; version anglaise : oral_en.md).

COULEURS (les mêmes sur toutes les figures, à garder dans les slides) :
  RoMa bleu #2a78d6 · LoFTR orange #eb6834 · SP+LightGlue vert #1baf7a · SIFT jaune #eda100
  Texte #2b2b29, texte secondaire #6b6a65.

QUEL FICHIER SUR QUELLE SLIDE (plan en 2 parties, détails dans oral.md)
 PARTIE 1 — LE TRAVAIL ET LES HYPOTHÈSES (aucun résultat ici)
  1  Titre ................. 3_images_exemple/{eth3d} + exemple_c3vd_trans_t2_a_0035_brute.jpg
  2  Pourquoi .............. 3_images_exemple/exemple_c3vd_trans_t2_a_0035_brute.jpg (fisheye)
  3  Hypothèses H1-H4 ...... texte seulement (tableau hypothèse / prédiction, voir oral.md)
  4  Méthode ............... 3_images_exemple/pipeline.png (anglais : pipeline_en.png)
                             option : 2_figures_methodes/matches_roma_c3vd.png (« ce qu'est un match »)
                             vert = match compatible avec la vraie pose (< 3 px), rouge = non
  5  Données ............... 1_figures_resultats/pairs_histograms.png
                             + 2_figures_methodes/c3vd_undistort_0035.png (avant / après correction)
 PARTIE 2 — ANALYSE, UNE HYPOTHÈSE PAR SLIDE
  6  H1 (ETH3D) ............ 1_figures_resultats/auc_curves_eth3d.png
  7  H2 (dégradation) ...... 1_figures_resultats/auc_curves_c3vd.png + domain_gap.png
                             (auc_curves.png = les deux côte à côte, si on préfère une seule image)
  8  H3 (sans détecteur) ... 1_figures_resultats/domain_gap.png puis c3vd_robustness.png
  9  H4 (mouvements, reflets) 1_figures_resultats/auc_by_level.png
                             + 2-3 vignettes recadrées de 1_figures_resultats/c3vd_failures.png
  10 Bilan ................. tableau des verdicts (dans oral.md)
  Secours (questions) ...... 1_figures_resultats/c3vd_error_vs_baseline.png (paires faciles),
                             2_figures_methodes/matches_*.png, 4_tableaux/final_table.tex

TABLEAUX (4_tableaux/)
  final_table.csv/.tex .... tableau complet (dataset x niveau x méthode) ; .tex = paquet booktabs
  domain_gap.csv/.tex ..... AUC@10 ETH3D, C3VD et écart
  c3vd_drift_check.csv .... AUC C3VD sans trans_t2_c / sans paires à > 100 images d'écart (AUC en 0-1)
  c3vd_failures.csv ....... les 12 paires de la galerie

CRÉDITS À METTRE SUR LES SLIDES QUI MONTRENT DES IMAGES
  ETH3D (Schöps et al., CVPR 2017), licence CC BY-NC-SA 4.0.
  C3VD (Bobrow et al., Medical Image Analysis 2023), licence CC BY-NC-SA 4.0.
"""


README_EN = """SLIDES KIT — talk on Wednesday 25 November 2026 (PDF on Moodle before 9 am)
Generated by scripts/07_slides_kit.py --lang en. Everything in this kit is in English.
The full plan, the key messages and the 10 likely questions are in oral_en.md (read it first).

COLOURS (the same on every figure, keep them in the slides):
  RoMa blue #2a78d6 · LoFTR orange #eb6834 · SP+LightGlue green #1baf7a · SIFT yellow #eda100
  Text #2b2b29, secondary text #6b6a65.

WHICH FILE ON WHICH SLIDE (2-part plan, details in oral_en.md)
 PART 1 — THE WORK AND THE HYPOTHESES (no results here)
  1  Title ................. 3_example_images/{eth3d} + example_c3vd_trans_t2_a_0035_raw.jpg
  2  Why ................... 3_example_images/example_c3vd_trans_t2_a_0035_raw.jpg (fisheye)
  3  Hypotheses H1-H4 ...... text only (hypothesis / prediction table, see oral_en.md)
  4  Method ................ 3_example_images/pipeline.png
                             optional: 2_method_figures/matches_roma_c3vd.png ("what a match is")
                             green = match consistent with the true pose (< 3 px), red = not
  5  Data .................. 1_result_figures/pairs_histograms.png
                             + 2_method_figures/c3vd_undistort_0035.png (before / after correction)
 PART 2 — ANALYSIS, ONE HYPOTHESIS PER SLIDE
  6  H1 (ETH3D) ............ 1_result_figures/auc_curves_eth3d.png
  7  H2 (degradation) ...... 1_result_figures/auc_curves_c3vd.png + domain_gap.png
                             (auc_curves.png = both side by side, if you prefer a single image)
  8  H3 (detector-free) .... 1_result_figures/domain_gap.png then c3vd_robustness.png
  9  H4 (motions, reflections) 1_result_figures/auc_by_level.png
                             + 2-3 cropped thumbnails from 1_result_figures/c3vd_failures.png
  10 Summary ............... table of verdicts (in oral_en.md)
  Backup (questions) ....... 1_result_figures/c3vd_error_vs_baseline.png (easy pairs),
                             2_method_figures/matches_*.png, 4_tables/final_table.tex

TABLES (4_tables/)
  final_table.csv/.tex .... full table (dataset x level x method); .tex = booktabs package
  domain_gap.csv/.tex ..... AUC@10 ETH3D, C3VD and gap (CSV in 0-1, .tex in %)
  c3vd_drift_check.csv .... C3VD AUC without trans_t2_c / without pairs > 100 frames apart (AUC in 0-1)
  c3vd_failures.csv ....... the 12 pairs of the failure gallery

CREDITS TO PUT ON SLIDES THAT SHOW IMAGES
  ETH3D (Schöps et al., CVPR 2017), licence CC BY-NC-SA 4.0.
  C3VD (Bobrow et al., Medical Image Analysis 2023), licence CC BY-NC-SA 4.0.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, default="fr", help="en -> results/slides_kit_en.zip, tout en anglais")
    lang = parser.parse_args().lang
    k = KIT[lang]
    cfg = load_config()
    files = kit_files(lang)
    missing = [str(src.relative_to(REPO_ROOT)) for src, _ in files if not src.exists()]
    if missing:
        raise FileNotFoundError("fichiers manquants (lancer les scripts listés en haut de ce fichier) :\n  "
                                + "\n  ".join(missing))
    out_zip = REPO_ROOT / "results" / k["zip"]
    base = out_zip.stem  # nom du dossier dans le zip : slides_kit ou slides_kit_en
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / base
        for src, sub in files:
            (root / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, root / sub / src.name)
        ex = root / k["examples"]
        ex.mkdir(parents=True, exist_ok=True)
        if lang == "fr":
            pipeline_figure(cfg, ex / "pipeline.png", "fr")
            pipeline_figure(cfg, ex / "pipeline_en.png", "en")
        else:
            pipeline_figure(cfg, ex / "pipeline.png", "en")
        name_eth = example_images(cfg, ex, lang)
        readme = README if lang == "fr" else README_EN
        (root / k["readme"]).write_text(readme.format(eth3d=name_eth), encoding="utf-8")
        shutil.make_archive(str(out_zip.with_suffix("")), "zip", root_dir=tmp, base_dir=base)
    print(f"-> {out_zip.relative_to(REPO_ROOT)} ({out_zip.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
