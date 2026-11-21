"""Étape 7 : rassemble tout ce qu'il faut pour faire les slides -> results/slides_kit.zip.

Contenu : docs/oral.md et docs/oral_en.md (plan, messages, questions ; FR et EN), les figures de résultats, des figures de contrôle
(dessins de matches, correction du fisheye), deux images d'exemple (ETH3D, C3VD brute), un schéma du
pipeline généré avec les réglages de configs/default.yaml, les tableaux (CSV + LaTeX) et un LISEZMOI.txt
qui dit quel fichier va sur quelle slide. Les données brutes sont seulement LUES (copie réduite).

Avant : 04_metrics.py, 05_figures.py, 06_failures.py, checks/matchers_check.py, checks/c3vd_check.py,
checks/c3vd_drift_check.py. Usage : python scripts/07_slides_kit.py
"""

import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from posebench.config import REPO_ROOT, load_config
from posebench.datasets import eth3d
from posebench.loading import read_pairs
from posebench.plotting import INK, MUTED, apply_style, color, label, methods

FIG = REPO_ROOT / "results" / "figures"
TABLES = REPO_ROOT / "results" / "tables"

# (fichier source, dossier dans le zip) ; tous obligatoires
FILES = [
    (REPO_ROOT / "docs" / "oral.md", "."),
    (REPO_ROOT / "docs" / "oral_en.md", "."),
    *[(FIG / f, "1_figures_resultats") for f in
      ["auc_curves.png", "domain_gap.png", "auc_by_level.png", "c3vd_failures.png",
       "c3vd_error_vs_baseline.png", "c3vd_robustness.png", "pairs_histograms.png"]],
    *[(FIG / "checks" / f"matches_{m}_{ds}.png", "2_figures_methodes")
      for ds in ["c3vd", "eth3d"] for m in ["sift", "sp_lightglue", "loftr", "roma"]],
    (FIG / "checks" / "c3vd_undistort_0035.png", "2_figures_methodes"),
    *[(TABLES / f, "4_tableaux") for f in
      ["final_table.csv", "final_table.tex", "domain_gap.csv", "domain_gap.tex",
       "c3vd_drift_check.csv", "c3vd_failures.csv"]],
]


def pipeline_figure(cfg, out):
    """Schéma du pipeline (slide 5) : 5 étapes, seule la 2e change ; réglages lus dans la config."""
    apply_style()
    fig, ax = plt.subplots(figsize=(16.2, 4.6))
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    r = cfg["ransac"]
    boxes = [
        ("Paire d'images\n+ calibration K", f"image réduite à\n{cfg['image']['long_side']} px (K aussi)"),
        ("Matcher", None),
        ("Matrice essentielle\n+ RANSAC", f"{r['method'].replace('USAC_', '')}, seuil {r['threshold_px']:g} px"),
        ("recoverPose\n→ R et t estimés", "OpenCV"),
        ("Comparaison à la\nvérité terrain", "erreurs en degrés\n→ AUC @5/10/20°"),
    ]
    w, h, gap, y = 2.75, 2.2, 0.45, 1.6
    for i, (title, sub) in enumerate(boxes):
        x = 0.25 + i * (w + gap)
        is_matcher = title == "Matcher"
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
    ax.text(0.25 + w + gap + w / 2, y - 0.3, "seule étape qui change", ha="center", fontsize=12,
            color="#2a78d6", fontweight="bold")
    ax.text(8.1, 0.55, f"Mêmes réglages pour toutes les méthodes : même image, au plus "
            f"{cfg['matching']['max_matches']} matches, même RANSAC, même vérité terrain ; poids publiés, "
            f"aucun réentraînement", ha="center", fontsize=12, color=INK)
    fig.savefig(out, dpi=cfg["figures"]["dpi"])
    plt.close(fig)


def example_images(cfg, out_dir):
    """Une image ETH3D (1re paire du CSV, réduite) et l'image C3VD brute de la figure de correction."""
    row = read_pairs(cfg, "eth3d").iloc[0]
    scene = {str(Path(i["path"]).relative_to(REPO_ROOT)): i
             for i in eth3d.load_scene(REPO_ROOT / cfg["eth3d"]["raw_dir"] / row["scene"])}
    img, _ = eth3d.load_image_resized(scene[row["image1"]], cfg["image"]["long_side"])
    name_eth = f"exemple_eth3d_{row['scene']}_{Path(row['image1']).stem}.jpg"
    cv2.imwrite(str(out_dir / name_eth), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    raw = REPO_ROOT / cfg["c3vd"]["raw_dir"] / "trans_t2_a" / "0035_color.png"
    img = cv2.imread(str(raw), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(raw)
    cv2.imwrite(str(out_dir / "exemple_c3vd_trans_t2_a_0035_brute.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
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
  4  Méthode ............... 3_images_exemple/pipeline.png
                             option : 2_figures_methodes/matches_roma_c3vd.png (« ce qu'est un match »)
                             vert = match compatible avec la vraie pose (< 3 px), rouge = non
  5  Données ............... 1_figures_resultats/pairs_histograms.png
                             + 2_figures_methodes/c3vd_undistort_0035.png (avant / après correction)
 PARTIE 2 — ANALYSE, UNE HYPOTHÈSE PAR SLIDE
  6  H1 (ETH3D) ............ 1_figures_resultats/auc_curves.png (panneau ETH3D)
  7  H2 (dégradation) ...... 1_figures_resultats/auc_curves.png (panneau C3VD) + domain_gap.png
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


def main():
    cfg = load_config()
    missing = [str(src.relative_to(REPO_ROOT)) for src, _ in FILES if not src.exists()]
    if missing:
        raise FileNotFoundError("fichiers manquants (lancer les scripts listés en haut de ce fichier) :\n  "
                                + "\n  ".join(missing))
    out_zip = REPO_ROOT / "results" / "slides_kit.zip"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "slides_kit"
        for src, sub in FILES:
            (root / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, root / sub / src.name)
        ex = root / "3_images_exemple"
        ex.mkdir(parents=True, exist_ok=True)
        pipeline_figure(cfg, ex / "pipeline.png")
        name_eth = example_images(cfg, ex)
        (root / "LISEZMOI.txt").write_text(README.format(eth3d=name_eth), encoding="utf-8")
        shutil.make_archive(str(out_zip.with_suffix("")), "zip", root_dir=tmp, base_dir="slides_kit")
    print(f"-> {out_zip.relative_to(REPO_ROOT)} ({out_zip.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
