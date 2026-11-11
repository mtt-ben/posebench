"""Interface commune des matchers : match(img1, img2) -> points (N x 2, N x 2) + scores.

Toutes les méthodes reçoivent exactement les mêmes images (BGR uint8, déjà réduites à
image.long_side par le chargeur) et renvoient des pixels dans ces images. Le plafond
matching.max_matches est appliqué ici, de la même façon pour tous.
"""

from abc import ABC, abstractmethod

import numpy as np


def keep_best(pts1, pts2, scores, max_matches):
    """Garde au plus max_matches matches, ceux qui ont le meilleur score (ordre conservé)."""
    pts1 = np.asarray(pts1, float).reshape(-1, 2)
    pts2 = np.asarray(pts2, float).reshape(-1, 2)
    scores = np.asarray(scores, float).reshape(-1)
    if len(scores) > max_matches:
        # tri stable sur -score : à score égal, on garde le premier (résultat reproductible)
        keep = np.sort(np.argsort(-scores, kind="stable")[:max_matches])
        pts1, pts2, scores = pts1[keep], pts2[keep], scores[keep]
    return pts1, pts2, scores


class Matcher(ABC):
    """Classe de base : chaque méthode définit `name`, `settings()` et `_match()`."""

    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.max_matches = int(cfg["matching"]["max_matches"])

    def settings(self):
        """Réglages qui changent le résultat : ils entrent dans la clé du cache.

        Les classes filles ajoutent leurs propres réglages (appeler super().settings()).
        """
        return {"method": self.name, "max_matches": self.max_matches, "long_side": self.cfg["image"]["long_side"]}

    @abstractmethod
    def _match(self, img1, img2):
        """Renvoie (pts1, pts2, scores) sans plafond ; score plus grand = match plus sûr."""

    # Pour mesurer temps et mémoire GPU de la même façon pour tous (redéfini par TorchMatcher)
    def reset_peak_memory(self):
        pass

    def synchronize(self):
        """Attend la fin des calculs (GPU asynchrone) : à appeler avant d'arrêter le chronomètre."""

    def peak_memory_mb(self):
        """Pic de mémoire GPU depuis reset_peak_memory (Mo) ; NaN pour une méthode sans GPU."""
        return float("nan")

    def match(self, img1, img2):
        """Matches entre deux images : dictionnaire pts1 (N, 2), pts2 (N, 2), scores (N,)."""
        pts1, pts2, scores = self._match(img1, img2)
        pts1, pts2, scores = keep_best(pts1, pts2, scores, self.max_matches)
        return {"pts1": pts1, "pts2": pts2, "scores": scores}
