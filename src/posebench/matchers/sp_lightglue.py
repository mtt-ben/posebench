"""Matcher SuperPoint + LightGlue (paquet lightglue).

1. SuperPoint (réseau) détecte jusqu'à sp_max_keypoints points par image et calcule un
   descripteur pour chacun ; l'image est passée en niveaux de gris par SuperPoint.
2. LightGlue (réseau « attention ») met en correspondance les deux ensembles de points en
   regardant les deux images à la fois ; score = confiance du match.
Réduction interne de SuperPoint désactivée (resize=None) : l'image garde la taille commune
(image.long_side). Coordonnées en sortie : centre du 1er pixel en (0, 0), comme OpenCV.
"""

import cv2
import torch
from lightglue import LightGlue, SuperPoint

from posebench.matchers.torch_base import TorchMatcher, empty_result, to_numpy


class SuperPointLightGlueMatcher(TorchMatcher):
    name = "sp_lightglue"

    def __init__(self, cfg):
        super().__init__(cfg)
        m = cfg["matching"]
        self.max_keypoints = int(m["sp_max_keypoints"])
        self.detection_threshold = float(m["sp_detection_threshold"])
        self.filter_threshold = float(m["lightglue_filter_threshold"])
        self.extractor = SuperPoint(max_num_keypoints=self.max_keypoints,
                                    detection_threshold=self.detection_threshold).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint", filter_threshold=self.filter_threshold).eval().to(self.device)

    def settings(self):
        return {**super().settings(), "max_keypoints": self.max_keypoints,
                "detection_threshold": self.detection_threshold, "filter_threshold": self.filter_threshold}

    def _to_tensor(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)

    @torch.inference_mode()
    def _match(self, img1, img2):
        f1 = self.extractor.extract(self._to_tensor(img1), resize=None)
        f2 = self.extractor.extract(self._to_tensor(img2), resize=None)
        out = self.matcher({"image0": f1, "image1": f2})
        matches = out["matches"][0]  # (K, 2) indices des points appariés
        if len(matches) == 0:
            return empty_result()
        pts1 = f1["keypoints"][0][matches[:, 0]]
        pts2 = f2["keypoints"][0][matches[:, 1]]
        return to_numpy(pts1), to_numpy(pts2), to_numpy(out["scores"][0])
