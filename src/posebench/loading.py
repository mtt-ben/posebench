"""Chargement d'une paire du benchmark : images, K et pose relative de vérité terrain.

C'est le seul endroit qui sait lire une ligne de data/pairs/*.csv. Tous les matchers reçoivent
donc exactement les mêmes images (même taille, même prétraitement) et toutes les poses estimées
sont comparées à la même vérité terrain :
- ETH3D : JPEG brut réduit à image.long_side, K réduit du même facteur ; pose monde -> caméra ;
- C3VD  : image déjà corrigée (pinhole, 1024 x 1024) et son K.txt ; pose caméra -> monde,
  vérité terrain = inv(T2) @ T1 (convention validée à l'étape 2b).
La pose relative suit la convention de cv2.recoverPose : X2 = R @ X1 + t.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from posebench.config import REPO_ROOT
from posebench.datasets import c3vd, eth3d
from posebench.geometry import relative_pose_from_cam_to_world, relative_pose_from_world_to_cam


def read_pairs(cfg, dataset):
    """Lit data/pairs/<dataset>.csv et ajoute une colonne pair_id unique et lisible."""
    df = pd.read_csv(REPO_ROOT / cfg["pairs"]["out_dir"] / f"{dataset}.csv")
    stem = lambda p: Path(p).stem  # noqa: E731
    df["pair_id"] = [f"{d}/{s}/{stem(a)}_{stem(b)}" for d, s, a, b in
                     zip(df["dataset"], df["scene"], df["image1"], df["image2"])]
    if not df["pair_id"].is_unique:
        raise ValueError(f"{dataset}.csv : identifiants de paires en double")
    return df


def subset_per_level(df, n_per_level, seed):
    """n paires tirées au hasard par niveau (graine fixe) ; None = toutes les paires."""
    if n_per_level is None:
        return df.reset_index(drop=True)
    parts = [g.sample(n=min(n_per_level, len(g)), random_state=seed) for _, g in df.groupby("level", sort=False)]
    return pd.concat(parts).reset_index(drop=True)


@lru_cache(maxsize=None)
def _eth3d_scene(scene_dir):
    # {chemin relatif au dépôt -> entrée de load_scene}, lu une seule fois par scène
    return {str(Path(img["path"]).relative_to(REPO_ROOT)): img for img in eth3d.load_scene(scene_dir)}


@lru_cache(maxsize=None)
def _c3vd_poses(raw_video_dir):
    # (le cache évite de relire pose.txt pour chaque paire)
    return c3vd.load_poses(Path(raw_video_dir) / "pose.txt")


def _c3vd_frame(path):
    """Numéro d'image à partir du nom de fichier corrigé NNNN.png."""
    return int(Path(path).stem)


def load_pair(row, cfg):
    """Une ligne du CSV -> dictionnaire img1, img2 (BGR uint8), K1, K2, R_gt, t_gt."""
    out = load_gt(row, cfg)
    if row["dataset"] == "eth3d":
        scene = _eth3d_scene(REPO_ROOT / cfg["eth3d"]["raw_dir"] / row["scene"])
        img1, K1 = eth3d.load_image_resized(scene[row["image1"]], cfg["image"]["long_side"])
        img2, K2 = eth3d.load_image_resized(scene[row["image2"]], cfg["image"]["long_side"])
        # garde-fou : le K de l'image réellement chargée doit être celui de la vérité terrain
        if not (np.allclose(K1, out["K1"]) and np.allclose(K2, out["K2"])):
            raise RuntimeError(f"{row['pair_id']} : K de l'image chargée différent du K de la vérité terrain")
    else:
        p1, p2 = REPO_ROOT / row["image1"], REPO_ROOT / row["image2"]
        img1, img2 = cv2.imread(str(p1), cv2.IMREAD_COLOR), cv2.imread(str(p2), cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"{p1} ou {p2} (lancer 01b_undistort_c3vd.py)")
        if max(img1.shape[:2]) != cfg["image"]["long_side"]:
            raise ValueError(f"{p1} : taille {img1.shape[:2]}, image.long_side = {cfg['image']['long_side']}")
    out.update(img1=img1, img2=img2)
    return out


def load_gt(row, cfg):
    """Seulement K1, K2 et la vérité terrain (sans lire les images) : pour l'étape 03, rapide."""
    if row["dataset"] == "eth3d":
        scene = _eth3d_scene(REPO_ROOT / cfg["eth3d"]["raw_dir"] / row["scene"])
        a, b = scene[row["image1"]], scene[row["image2"]]
        new_w, new_h = eth3d.resized_shape(a["width"], a["height"], cfg["image"]["long_side"])
        K1 = eth3d.scale_K_for_resize(a["K"], a["width"], a["height"], new_w, new_h)
        new_w, new_h = eth3d.resized_shape(b["width"], b["height"], cfg["image"]["long_side"])
        K2 = eth3d.scale_K_for_resize(b["K"], b["width"], b["height"], new_w, new_h)
        R_gt, t_gt = relative_pose_from_world_to_cam(a["R"], a["t"], b["R"], b["t"])
    elif row["dataset"] == "c3vd":
        poses = _c3vd_poses(REPO_ROOT / cfg["c3vd"]["raw_dir"] / row["scene"])
        p1, p2 = REPO_ROOT / row["image1"], REPO_ROOT / row["image2"]
        K1 = K2 = np.loadtxt(p1.parent / "K.txt")
        R_gt, t_gt = relative_pose_from_cam_to_world(poses[_c3vd_frame(p1)], poses[_c3vd_frame(p2)])
    else:
        raise ValueError(f"dataset inconnu : {row['dataset']}")
    return {"K1": K1, "K2": K2, "R_gt": R_gt, "t_gt": t_gt}
