"""Géométrie : pose relative de vérité terrain, erreurs angulaires (degrés), mise à l'échelle de K.

Convention de sortie (la même que cv2.recoverPose) : la pose relative (R, t) envoie un point
exprimé dans le repère de la caméra 1 vers le repère de la caméra 2 :  X2 = R @ X1 + t.
"""

import numpy as np


def relative_pose_from_world_to_cam(R1, t1, R2, t2):
    """Pose relative à partir de deux poses monde -> caméra (convention COLMAP, ETH3D).

    Chaque caméra i vérifie X_i = R_i @ X_monde + t_i.
    """
    R1, R2 = np.asarray(R1, float), np.asarray(R2, float)
    t1, t2 = np.asarray(t1, float).reshape(3), np.asarray(t2, float).reshape(3)
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1
    return R_rel, t_rel


def relative_pose_from_cam_to_world(T1, T2):
    """Pose relative à partir de deux matrices 4x4 caméra -> monde (convention C3VD).

    Chaque matrice vérifie X_monde = T_i @ X_i, donc X2 = inv(T2) @ T1 @ X1.
    """
    T_rel = np.linalg.inv(np.asarray(T2, float)) @ np.asarray(T1, float)
    return T_rel[:3, :3], T_rel[:3, 3]


def rotation_angle_deg(R):
    """Angle (en degrés) de la rotation R, autour de son axe."""
    # trace(R) = 1 + 2 cos(angle) ; clip pour éviter les erreurs d'arrondi hors de [-1, 1]
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def rotation_error_deg(R_est, R_gt):
    """Erreur de rotation (degrés) : angle de la rotation qui sépare R_est de R_gt."""
    return rotation_angle_deg(np.asarray(R_est, float).T @ np.asarray(R_gt, float))


def translation_error_deg(t_est, t_gt):
    """Erreur de direction de translation (degrés), sans tenir compte de l'échelle.

    Avec deux images, t n'est connu qu'à un facteur près (et au signe près) : on mesure l'angle
    entre les deux directions et on garde min(angle, 180 - angle), comme dans la littérature
    (SuperGlue, LoFTR, LightGlue), pour que les chiffres soient comparables.
    """
    t_est = np.asarray(t_est, float).reshape(3)
    t_gt = np.asarray(t_gt, float).reshape(3)
    n_est, n_gt = np.linalg.norm(t_est), np.linalg.norm(t_gt)
    if n_est == 0 or n_gt == 0:
        # direction indéfinie : une telle paire ne doit pas être dans le benchmark
        raise ValueError("translation nulle : direction indéfinie")
    cos_angle = np.clip(np.dot(t_est, t_gt) / (n_est * n_gt), -1.0, 1.0)
    angle = float(np.degrees(np.arccos(cos_angle)))
    return min(angle, 180.0 - angle)


def scale_intrinsics(K, scale_x, scale_y=None):
    """Adapte K à une image redimensionnée d'un facteur (scale_x, scale_y).

    Les focales et le point principal sont multipliés par le même facteur que l'image.
    Hypothèse : coordonnées de pixel où le centre du premier pixel est en (0, 0)
    (convention OpenCV) ; l'écart avec la convention « coin en (0, 0) » est d'un demi-pixel
    dans l'image réduite, négligeable devant le seuil RANSAC.
    """
    scale_y = scale_x if scale_y is None else scale_y
    K_new = np.asarray(K, float).copy()
    K_new[0, :] *= scale_x  # fx, (skew), cx
    K_new[1, :] *= scale_y  # fy, cy
    return K_new


def quaternion_to_rotation(qw, qx, qy, qz):
    """Matrice de rotation 3x3 à partir d'un quaternion (w, x, y, z), ordre utilisé par COLMAP.

    Le quaternion est normalisé d'abord (les fichiers texte sont arrondis).
    """
    q = np.array([qw, qx, qy, qz], float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def angle_between_deg(v1, v2):
    """Angle (degrés) entre deux vecteurs 3D, de 0 à 180."""
    v1, v2 = np.asarray(v1, float).reshape(3), np.asarray(v2, float).reshape(3)
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def viewing_direction_world_to_cam(R):
    """Direction de visée (axe optique +z) dans le repère du monde, pour une pose monde -> caméra.

    X_cam = R @ X_monde + t, donc l'axe z de la caméra vaut R.T @ (0, 0, 1) = 3e ligne de R.
    """
    return np.asarray(R, float)[2, :].copy()


def viewing_direction_cam_to_world(T):
    """Direction de visée (axe optique +z) dans le repère du monde, pour une matrice caméra -> monde."""
    return np.asarray(T, float)[:3, 2].copy()


def epipolar_distance_px(pts1, pts2, K1, K2, R, t):
    """Distance (px) de chaque match à sa ligne épipolaire, calculée avec la pose (R, t).

    Pour chaque match, on prend la plus grande des deux distances (point 2 à la ligne venue du
    point 1, et l'inverse). Un match parfait avec la bonne pose donne 0 ; un faux match, une grande valeur.
    """
    pts1, pts2 = np.asarray(pts1, float).reshape(-1, 2), np.asarray(pts2, float).reshape(-1, 2)
    t = np.asarray(t, float).ravel()
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K2).T @ tx @ np.asarray(R, float) @ np.linalg.inv(K1)  # matrice fondamentale
    x1 = np.column_stack([pts1, np.ones(len(pts1))])
    x2 = np.column_stack([pts2, np.ones(len(pts2))])
    l2 = x1 @ F.T  # lignes dans l'image 2
    l1 = x2 @ F    # lignes dans l'image 1
    d2 = np.abs(np.sum(l2 * x2, axis=1)) / np.linalg.norm(l2[:, :2], axis=1)
    d1 = np.abs(np.sum(l1 * x1, axis=1)) / np.linalg.norm(l1[:, :2], axis=1)
    return np.maximum(d1, d2)
