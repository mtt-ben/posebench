"""Matcher dense RoMa (paquet romatch, poids outdoor), sous-échantillonné à max_matches.

RoMa calcule, pour CHAQUE pixel de l'image 1, sa position dans l'image 2 et une confiance
(correspondance « dense »), avec un réseau pré-entraîné (DINOv2) + un affinage. On tire ensuite
max_matches matches avec la fonction officielle model.sample (tirage au hasard pondéré par la
confiance et réparti dans l'image) ; la graine de torch est fixée avant chaque paire.
Différences avec les autres méthodes : images en couleur ; redimensionnées en interne en carré
(roma_coarse_res, puis roma_upsample_res) sans garder les proportions ; les coordonnées sont
ramenées à la taille de l'image d'origine. RoMa compte les pixels depuis le coin du 1er pixel :
on retire 0,5 px pour la convention OpenCV (centre du 1er pixel en (0, 0)).
Corrélation locale : l'extension compilée 'local_corr' n'étant pas installée, on utilise la version
PyTorch pur du même calcul (roma_custom_corr: false), comme romatch le fait sur Windows / macOS.
"""

import cv2
import torch
from PIL import Image

from posebench.matchers.torch_base import TorchMatcher, to_numpy


class RoMaMatcher(TorchMatcher):
    name = "roma"

    def __init__(self, cfg):
        super().__init__(cfg)
        from romatch import roma_indoor, roma_outdoor

        m = cfg["matching"]
        self.weights = m["roma_weights"]
        self.coarse_res = int(m["roma_coarse_res"])
        self.upsample_res = int(m["roma_upsample_res"])
        self.custom_corr = bool(m["roma_custom_corr"])
        build = {"outdoor": roma_outdoor, "indoor": roma_indoor}[self.weights]
        self.model = build(device=self.device, coarse_res=self.coarse_res, upsample_res=self.upsample_res,
                           use_custom_corr=self.custom_corr)
        self.model.eval()

    def settings(self):
        return {**super().settings(), "weights": self.weights, "coarse_res": self.coarse_res,
                "upsample_res": self.upsample_res, "custom_corr": self.custom_corr, "seed": self.seed}

    @staticmethod
    def _to_pil(img):
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    @torch.inference_mode()
    def _match(self, img1, img2):
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        warp, certainty = self.model.match(self._to_pil(img1), self._to_pil(img2), device=self.device)
        torch.manual_seed(self.seed)  # le tirage des matches est aléatoire : graine fixe par paire
        matches, conf = self.model.sample(warp, certainty, num=self.max_matches)
        k1, k2 = self.model.to_pixel_coordinates(matches, h1, w1, h2, w2)
        return to_numpy(k1) - 0.5, to_numpy(k2) - 0.5, to_numpy(conf)
