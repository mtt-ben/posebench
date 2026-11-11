"""Tests des 3 matchers par réseau (SuperPoint+LightGlue, LoFTR, RoMa) sur une vraie image ETH3D.

Ces tests sont sautés s'il n'y a pas de GPU, si les poids ne sont pas déjà téléchargés (un test ne
doit jamais lancer un téléchargement de 1,7 Go) ou si ETH3D est absent. Ils vérifient :
- les matches tombent au bon endroit sur une image déformée par une transformation connue ;
- le plafond max_matches est respecté et les tableaux ont la bonne forme ;
- le même calcul relancé donne le même résultat (RoMa : tirage avec graine fixe).
Durée : ~20 s (chargement des réseaux).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from posebench.config import REPO_ROOT, load_config
from posebench.matchers import build_matcher

HUB = Path(torch.hub.get_dir()) / "checkpoints"
WEIGHTS = {
    "sp_lightglue": ["superpoint_v1.pth", "superpoint_lightglue_v0-1_arxiv.pth"],
    "loftr": ["loftr_outdoor.ckpt"],
    "roma": ["roma_outdoor.pth", "dinov2_vitl14_pretrain.pth"],
}
IMAGE = REPO_ROOT / "data/raw/eth3d/relief/images/dslr_images_undistorted/DSC_0432.JPG"


def _skip_reason(method):
    if not torch.cuda.is_available():
        return "pas de GPU"
    missing = [w for w in WEIGHTS[method] if not (HUB / w).exists()]
    if missing:
        return f"poids non téléchargés : {missing} (lancer scripts/checks/matchers_check.py)"
    if not IMAGE.exists():
        return "image ETH3D absente (data/ non versionné)"
    return None


@pytest.fixture(scope="module")
def image_pair():
    img = cv2.imread(str(IMAGE), cv2.IMREAD_REDUCED_COLOR_4)
    h, w = img.shape[:2]
    s = 1024 / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    a = np.radians(8)
    A = 0.9 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    H = np.eye(3)
    H[:2, :2], H[:2, 2] = A, c - A @ c + np.array([20.0, -10.0])
    return img, cv2.warpPerspective(img, H, (w, h)), H


@pytest.mark.parametrize("method", list(WEIGHTS))
def test_deep_matcher_known_transform_and_reproducible(method, image_pair):
    reason = _skip_reason(method)
    if reason:
        pytest.skip(reason)
    cfg = load_config()
    img1, img2, H = image_pair
    matcher = build_matcher(method, cfg)
    out = matcher.match(img1, img2)
    n = len(out["pts1"])
    assert 100 < n <= cfg["matching"]["max_matches"]
    assert out["pts1"].shape == out["pts2"].shape == (n, 2) and out["scores"].shape == (n,)
    pred = cv2.perspectiveTransform(out["pts1"].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(out["pts2"] - pred, axis=1)
    assert np.mean(err < 3) > 0.9                     # >90 % des matches au bon endroit
    good = err < 3
    assert np.all(np.abs(np.median(out["pts2"][good] - pred[good], axis=0)) < 0.3)  # pas de gros décalage
    again = matcher.match(img1, img2)                 # même calcul -> même résultat (à 0,01 px près)
    assert len(again["pts1"]) == n
    np.testing.assert_allclose(again["pts1"], out["pts1"], atol=1e-2)
    np.testing.assert_allclose(again["pts2"], out["pts2"], atol=1e-2)
    del matcher
    torch.cuda.empty_cache()
