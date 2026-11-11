"""Lecture ETH3D au format COLMAP (cameras.txt, images.txt) : images, K, poses monde->caméra.

Organisation d'une scène (vérifiée sur les 13 scènes d'entraînement DSLR « undistorted ») :
    <scène>/images/dslr_images_undistorted/DSC_xxxx.JPG
    <scène>/dslr_calibration_undistorted/cameras.txt, images.txt, points3D.txt
Caméras : modèle PINHOLE (fx, fy, cx, cy), images déjà corrigées de la distorsion.
Poses (images.txt) : quaternion (w, x, y, z) + translation, monde -> caméra :
X_caméra = R @ X_monde + t.

Convention de pixels : COLMAP place le centre du premier pixel en (0,5 ; 0,5), OpenCV en (0, 0).
On convertit tout (K et points 2D) vers la convention OpenCV en retirant 0,5 px, pour que K
soit directement utilisable avec les matches et cv2 (comme pour C3VD).
"""

from pathlib import Path

import cv2
import numpy as np

from posebench.geometry import quaternion_to_rotation

CALIB_DIR = "dslr_calibration_undistorted"
IMAGE_DIR = "images"


def _data_lines(path):
    """Lignes utiles d'un fichier texte COLMAP (sans les commentaires #)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if not line.startswith("#")]


def read_cameras(path):
    """cameras.txt -> {camera_id: {"width", "height", "K"}} ; K en convention OpenCV."""
    cameras = {}
    for line in _data_lines(path):
        if not line.strip():
            continue
        parts = line.split()
        cam_id, model, width, height = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        if model != "PINHOLE":
            raise ValueError(f"{path} : modèle {model} non géré (PINHOLE attendu)")
        fx, fy, cx, cy = map(float, parts[4:8])
        K = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]])
        cameras[cam_id] = {"width": width, "height": height, "K": K}
    return cameras


def read_images(path):
    """images.txt -> liste de dictionnaires (une entrée par image).

    Chaque image occupe 2 lignes : (id, qw, qx, qy, qz, tx, ty, tz, camera_id, nom) puis la
    liste des observations (x, y, point3D_id). On ne garde que les observations reliées à un
    point 3D (id != -1), avec x, y en convention OpenCV.
    """
    lines = _data_lines(path)
    if len(lines) % 2 and not lines[-1].strip():
        lines = lines[:-1]  # ligne vide finale
    if len(lines) % 2:
        raise ValueError(f"{path} : nombre de lignes impair, 2 lignes par image attendues")
    images = []
    for header, obs in zip(lines[0::2], lines[1::2]):
        p = header.split()
        values = np.array(obs.split(), float).reshape(-1, 3) if obs.strip() else np.zeros((0, 3))
        valid = values[:, 2] >= 0
        images.append({
            "image_id": int(p[0]),
            "R": quaternion_to_rotation(*map(float, p[1:5])),
            "t": np.array(p[5:8], float),
            "camera_id": int(p[8]),
            "name": p[9],
            "points2d": values[valid, :2] - 0.5,
            "point3d_ids": values[valid, 2].astype(np.int64),
        })
    return images


def read_points3d(path):
    """points3D.txt -> {point3D_id: (x, y, z)} sous forme de deux tableaux (ids (N,), xyz (N, 3))."""
    rows = [line.split()[:4] for line in _data_lines(path) if line.strip()]
    data = np.array(rows, float).reshape(-1, 4)
    return data[:, 0].astype(np.int64), data[:, 1:4]


def load_scene(scene_dir):
    """Toutes les images d'une scène : chemin, K (pleine résolution), taille, R, t, points vus."""
    scene_dir = Path(scene_dir)
    cameras = read_cameras(scene_dir / CALIB_DIR / "cameras.txt")
    images = read_images(scene_dir / CALIB_DIR / "images.txt")
    for img in images:
        cam = cameras[img["camera_id"]]
        img.update(path=scene_dir / IMAGE_DIR / img["name"], K=cam["K"],
                   width=cam["width"], height=cam["height"])
    return sorted(images, key=lambda im: im["name"])


def list_scenes(raw_dir):
    """Sous-dossiers de raw_dir qui contiennent une calibration COLMAP (= une scène)."""
    return sorted(p.parent.parent for p in Path(raw_dir).glob(f"*/{CALIB_DIR}/images.txt"))


def resized_shape(width, height, long_side):
    """Nouvelle taille (largeur, hauteur) quand le plus grand côté devient long_side px."""
    scale = long_side / max(width, height)
    return int(round(width * scale)), int(round(height * scale))


def scale_K_for_resize(K, width, height, new_width, new_height):
    """K de l'image redimensionnée, en convention OpenCV (centre du 1er pixel en (0, 0)).

    Un pixel u devient s * (u + 0,5) - 0,5 : les focales sont multipliées par s, et le point
    principal suit la même formule. C'est aussi ce que fait cv2.resize.
    """
    sx, sy = new_width / width, new_height / height
    K_new = np.asarray(K, float).copy()
    K_new[0, 0], K_new[0, 2] = K[0, 0] * sx, (K[0, 2] + 0.5) * sx - 0.5
    K_new[1, 1], K_new[1, 2] = K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5
    return K_new


def scale_points_for_resize(points, width, height, new_width, new_height):
    """Mêmes formules que scale_K_for_resize, pour des points 2D (N, 2)."""
    s = np.array([new_width / width, new_height / height])
    return (np.asarray(points, float) + 0.5) * s - 0.5


def load_image_resized(image, long_side):
    """Lit une image ETH3D et la réduit à long_side px (plus grand côté) ; renvoie (image, K).

    `image` est une entrée de load_scene. Interpolation INTER_AREA (adaptée à la réduction).
    L'orientation EXIF est ignorée (aucune image ETH3D n'en a, vérifié), pour rester
    cohérent avec la calibration.
    """
    img = cv2.imread(str(image["path"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(image["path"])
    h, w = img.shape[:2]
    if (w, h) != (image["width"], image["height"]):
        raise ValueError(f"{image['path']} : taille {w}x{h}, calibration {image['width']}x{image['height']}")
    new_w, new_h = resized_shape(w, h, long_side)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img, scale_K_for_resize(image["K"], w, h, new_w, new_h)
