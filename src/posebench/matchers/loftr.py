"""Matcher LoFTR sans détecteur (Kornia, poids outdoor).

LoFTR ne cherche pas de points à l'avance : il découpe l'image en carrés de 8 x 8 px, compare
tous les carrés des deux images (réseau « attention »), puis affine la position au pixel près.
Il travaille en niveaux de gris. Score = confiance du match.
Contrainte : largeur et hauteur multiples de 8. On coupe les quelques pixels en trop en bas et
à droite (au plus 7 px ; ETH3D 1024 x 682 -> 1024 x 680) : les coordonnées restent valables
dans l'image d'origine, rien n'est redimensionné.
"""

import cv2
import kornia.feature as KF
import torch

from posebench.matchers.torch_base import TorchMatcher, empty_result, to_numpy


class LoFTRMatcher(TorchMatcher):
    name = "loftr"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.weights = cfg["matching"]["loftr_weights"]
        self.model = KF.LoFTR(pretrained=self.weights).eval().to(self.device)

    def settings(self):
        return {**super().settings(), "weights": self.weights}

    def _to_tensor(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        gray = gray[: h - h % 8, : w - w % 8]  # recadrage en bas / à droite seulement
        return torch.from_numpy(gray)[None, None].float().div(255).to(self.device)

    @torch.inference_mode()
    def _match(self, img1, img2):
        out = self.model({"image0": self._to_tensor(img1), "image1": self._to_tensor(img2)})
        if len(out["keypoints0"]) == 0:
            return empty_result()
        return to_numpy(out["keypoints0"]), to_numpy(out["keypoints1"]), to_numpy(out["confidence"])
