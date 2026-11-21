"""Style commun des figures du rapport et des slides (étape 6).

Un seul endroit pour les couleurs, l'ordre et les noms des méthodes (lus dans la section
`figures` de configs/default.yaml) : chaque méthode a la même couleur sur toutes les figures.
"""

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit seulement des PNG
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#2b2b29", "#6b6a65", "#e4e3de"  # texte, texte secondaire, grille


def apply_style():
    """Réglages matplotlib lisibles en slides : grandes polices, axes discrets, grille légère."""
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12,
        "ytick.labelsize": 12, "legend.fontsize": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "savefig.bbox": "tight",
    })


def methods(cfg, present=None):
    """Méthodes dans l'ordre de la config (seulement celles de `present` si donné)."""
    order = cfg["figures"]["method_order"]
    return [m for m in order if present is None or m in set(present)]


def color(cfg, method):
    return cfg["figures"]["method_colors"][method]


def label(cfg, method):
    return cfg["figures"]["method_labels"][method]


LANGS = ("fr", "en")  # langues des figures et tableaux (slides en français ou en anglais)


def num(value, decimals=1, lang="fr"):
    """Nombre formaté pour une figure : virgule décimale en français, point en anglais ; vrai signe moins."""
    text = f"{value:.{decimals}f}".replace("-", "−")
    return text.replace(".", ",") if lang == "fr" else text


def fr(value, decimals=1):
    """Nombre au format français (virgule décimale, vrai signe moins)."""
    return num(value, decimals, "fr")


def lang_dir(base, lang):
    """Dossier de sortie d'une langue : `base` pour le français, `base/en` pour l'anglais."""
    if lang not in LANGS:
        raise ValueError(f"langue inconnue : {lang} (attendu : {LANGS})")
    return base if lang == "fr" else base / "en"


def level_label(cfg, level, lang="fr"):
    """Nom affiché d'un niveau de difficulté (« all » = tous niveaux)."""
    labels = cfg["figures"]["level_labels" if lang == "fr" else "level_labels_en"]
    return labels.get(level, {"fr": "tous", "en": "all"}[lang])


def spread_labels(y, min_gap):
    """Décale verticalement des étiquettes (positions y) pour qu'elles ne se chevauchent pas.

    Garde l'ordre des valeurs ; renvoie les nouvelles positions (même ordre que l'entrée).
    """
    y = np.asarray(y, float)
    order = np.argsort(y)
    placed = y[order].copy()
    for i in range(1, len(placed)):  # on pousse vers le haut ce qui est trop près du précédent
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    shift = max(0.0, placed[-1] - y[order][-1]) / 2 if len(placed) else 0.0
    placed -= shift  # on recentre le paquet autour des vraies valeurs
    for i in range(len(placed) - 2, -1, -1):  # et on vérifie l'écart dans l'autre sens
        placed[i] = min(placed[i], placed[i + 1] - min_gap)
    out = np.empty_like(placed)
    out[order] = placed
    return out


def match_canvas(img1, img2, pts1, pts2, good, n_max=300, seed=0):
    """Image 1 | image 2 (BGR) avec au plus n_max matches tirés au hasard : vert = good, rouge = non."""
    import cv2

    h = max(img1.shape[0], img2.shape[0])
    pad = lambda im: np.vstack([im, np.zeros((h - im.shape[0], im.shape[1], 3), np.uint8)])  # noqa: E731
    canvas = np.hstack([pad(img1), pad(img2)])
    w1 = img1.shape[1]
    idx = np.random.default_rng(seed).permutation(len(pts1))[:n_max]
    for i in idx:
        c = (60, 200, 60) if good[i] else (40, 40, 230)
        p = (int(round(pts1[i, 0])), int(round(pts1[i, 1])))
        q = (int(round(pts2[i, 0])) + w1, int(round(pts2[i, 1])))
        cv2.line(canvas, p, q, c, 2, cv2.LINE_AA)
        cv2.circle(canvas, p, 4, c, -1, cv2.LINE_AA)
        cv2.circle(canvas, q, 4, c, -1, cv2.LINE_AA)
    return canvas
