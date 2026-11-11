"""Matcher SIFT (OpenCV) + test de Lowe : baseline classique.

1. On détecte des points SIFT dans chaque image (en niveaux de gris) et on calcule leur
   descripteur (empreinte de 128 nombres du voisinage).
2. Pour chaque point de l'image 1, on cherche les 2 descripteurs les plus proches dans l'image 2.
3. Test de Lowe : on garde le match seulement si le 1er est nettement meilleur que le 2e
   (distance1 < ratio x distance2). Score = 1 - distance1 / distance2 (plus grand = plus sûr).
"""

import cv2
import numpy as np

from posebench.matchers.base import Matcher


class SiftMatcher(Matcher):
    name = "sift"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ratio = float(cfg["matching"]["sift_ratio"])
        self.nfeatures = int(cfg["matching"]["sift_nfeatures"])
        self.sift = cv2.SIFT_create(nfeatures=self.nfeatures)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def settings(self):
        return {**super().settings(), "ratio": self.ratio, "nfeatures": self.nfeatures}

    def _detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return self.sift.detectAndCompute(gray, None)

    def _match(self, img1, img2):
        k1, d1 = self._detect(img1)
        k2, d2 = self._detect(img2)
        empty = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
            return empty
        pts1, pts2, scores = [], [], []
        for pair in self.bf.knnMatch(d1, d2, k=2):
            if len(pair) < 2:
                continue
            m, n = pair
            if n.distance > 0 and m.distance < self.ratio * n.distance:
                pts1.append(k1[m.queryIdx].pt)
                pts2.append(k2[m.trainIdx].pt)
                scores.append(1.0 - m.distance / n.distance)
        if not scores:
            return empty
        return np.array(pts1), np.array(pts2), np.array(scores)
