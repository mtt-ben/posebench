"""Lecture C3VD : images couleur et pose.txt (matrices 4x4 caméra->monde).

Format de pose.txt (vérifié sur les données et dans le code de rendu officiel DurrLab/C3VD,
RenderingModule.cpp) : une ligne par image, 16 nombres séparés par des virgules = matrice 4x4
écrite **colonne par colonne**. C'est la matrice caméra -> monde (X_monde = T @ X_caméra),
en millimètres, avec la caméra qui regarde vers +z.
"""

from pathlib import Path

import numpy as np


def load_poses(path):
    """Lit pose.txt et renvoie un tableau (N, 4, 4) de matrices caméra -> monde."""
    values = np.loadtxt(path, delimiter=",", ndmin=2)
    if values.shape[1] != 16:
        raise ValueError(f"{path} : {values.shape[1]} valeurs par ligne, 16 attendues")
    # reshape remplit ligne par ligne ; le fichier est colonne par colonne -> on transpose
    return values.reshape(-1, 4, 4).transpose(0, 2, 1)


def list_color_images(video_dir):
    """Liste triée des images couleur NNNN_color.png d'une vidéo."""
    return sorted(Path(video_dir).glob("*_color.png"))


def load_video(video_dir):
    """Images couleur + poses d'une vidéo ; vérifie qu'il y a une pose par image."""
    video_dir = Path(video_dir)
    images = list_color_images(video_dir)
    poses = load_poses(video_dir / "pose.txt")
    if len(images) != len(poses):
        raise ValueError(f"{video_dir} : {len(images)} images mais {len(poses)} poses")
    return {"name": video_dir.name, "images": images, "poses": poses}


def list_videos(raw_dir):
    """Sous-dossiers de raw_dir qui contiennent un pose.txt (= une vidéo)."""
    return sorted(p.parent for p in Path(raw_dir).glob("*/pose.txt"))
