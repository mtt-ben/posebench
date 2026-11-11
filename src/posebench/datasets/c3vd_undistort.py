"""Correction de la distorsion omnidirectionnelle de C3VD : image brute -> image pinhole + K.

Modèle de Scaramuzza, implémenté comme dans le code de rendu officiel (DurrLab/C3VD,
render/Render.cu : pixel2Ray et forwardProjectVertex ; render/Intrinsics.h) :
- un pixel (u, v) est d'abord recentré : (u - cx, v - cy) ;
- puis « dé-étiré » par l'inverse de la matrice S ;
- le rayon 3D vaut (x, y, a0 + a2*rho^2 + a3*rho^3 + a4*rho^4), avec rho = distance au centre.

Fichier de calibration : une ligne « width height cx cy a0 a2 a3 a4 e f g ».
Dans Intrinsics.h, S = glm::mat2(c, d, e, 1) ; glm range les valeurs colonne par colonne,
donc S = [[c, e], [d, 1]], soit avec les noms de notre fichier : S = [[e, g], [f, 1]].
Pixels : centre du premier pixel en (0, 0), comme OpenCV et le rendu officiel.
"""

import cv2
import numpy as np


def load_omni_calibration(path):
    """Lit le fichier de calibration omnidirectionnelle et renvoie un dictionnaire."""
    width, height, cx, cy, a0, a2, a3, a4, e, f, g = np.loadtxt(path, dtype=float)
    return {
        "width": int(width),
        "height": int(height),
        "center": np.array([cx, cy]),
        # coefficients du polynôme pour rho^0, rho^1, ..., rho^4 (pas de terme en rho^1)
        "poly": np.array([a0, 0.0, a2, a3, a4]),
        "stretch": np.array([[e, g], [f, 1.0]]),
    }


def _poly_z(calib, rho):
    """Composante z du rayon pour une distance rho au centre (en pixels « dé-étirés »)."""
    return np.polynomial.polynomial.polyval(rho, calib["poly"])


def pixel_to_ray(uv, calib):
    """Pixels bruts (N, 2) -> directions 3D unitaires (N, 3) dans le repère de la caméra."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    xy = (uv - calib["center"]) @ np.linalg.inv(calib["stretch"]).T
    rho = np.linalg.norm(xy, axis=1)
    rays = np.column_stack([xy, _poly_z(calib, rho)])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _angle_to_rho_table(calib, step=0.05):
    """Table « angle à l'axe optique -> rho », pour inverser le polynôme sans résoudre d'équation."""
    rho_max = float(np.hypot(calib["width"], calib["height"]))
    rho = np.arange(0.0, rho_max, step)
    angle = np.arctan2(rho, _poly_z(calib, rho))
    if np.any(np.diff(angle) <= 0):
        raise ValueError("calibration : l'angle ne croît pas avec rho, table non inversible")
    return angle, rho


def ray_to_pixel(rays, calib):
    """Directions 3D (N, 3) dans le repère de la caméra -> pixels bruts (N, 2)."""
    rays = np.asarray(rays, float).reshape(-1, 3)
    r_xy = np.linalg.norm(rays[:, :2], axis=1)
    angle_table, rho_table = _angle_to_rho_table(calib)
    angle = np.arctan2(r_xy, rays[:, 2])
    if np.any(angle > angle_table[-1]):
        raise ValueError("rayon hors du champ de vue de la calibration")
    rho = np.interp(angle, angle_table, rho_table)
    # direction dans le plan image (rayon exactement sur l'axe -> centre de l'image)
    direction = np.divide(rays[:, :2], r_xy[:, None], out=np.zeros_like(rays[:, :2]), where=r_xy[:, None] > 0)
    return (rho[:, None] * direction) @ calib["stretch"].T + calib["center"]


def pinhole_intrinsics(size, fov_deg):
    """K d'une image pinhole carrée de côté `size` px couvrant `fov_deg` degrés (bord à bord)."""
    focal = (size / 2) / np.tan(np.radians(fov_deg) / 2)
    c = (size - 1) / 2  # centre de l'image, pixels centrés sur des entiers
    return np.array([[focal, 0.0, c], [0.0, focal, c], [0.0, 0.0, 1.0]])


def build_undistort_maps(calib, size, fov_deg):
    """Tables de correspondance pour cv2.remap : pixel corrigé -> pixel brut ; renvoie aussi K."""
    K = pinhole_intrinsics(size, fov_deg)
    u, v = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
    # rayon de chaque pixel de l'image corrigée : K^-1 @ (u, v, 1)
    rays = np.column_stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(u.size)])
    raw = ray_to_pixel(rays, calib).reshape(size, size, 2).astype(np.float32)
    return raw[..., 0], raw[..., 1], K


def undistort_image(image, map_x, map_y):
    """Applique la correction (interpolation bilinéaire ; hors de l'image brute -> noir)."""
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def undistort_depth(depth, map_x, map_y):
    """Même correction pour une carte de profondeur (mm, NaN = pas de mesure).

    Plus proche voisin (pas d'interpolation : on ne mélange pas deux profondeurs de part et
    d'autre d'un bord) ; hors de l'image brute -> NaN.
    """
    filled = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    out = cv2.remap(filled, map_x, map_y, interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(float)
    out[out <= 0] = np.nan
    return out
