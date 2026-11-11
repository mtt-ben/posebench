"""Sélection des paires d'images par niveau de difficulté (facile / moyen / difficile).

Principe commun aux deux datasets :
1. on liste toutes les paires « candidates » d'une même scène / vidéo ;
2. on leur donne un niveau d'après une mesure du mouvement entre les deux caméras :
   - ETH3D : angle entre les directions de visée (degrés) ;
   - C3VD  : distance parcourue par la caméra (mm), car les rotations y sont faibles (< 15°) ;
3. on écarte les paires sans recouvrement suffisant (les deux images ne voient pas la même chose) ;
   pour C3VD, recouvrement = le plus petit des deux sens (image 1 -> 2 et image 2 -> 1) ;
4. on tire au hasard (graine fixe) au plus `per_level` paires par niveau, en option réparties
   le plus également possible entre les scènes.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from posebench.geometry import (
    angle_between_deg,
    relative_pose_from_cam_to_world,
    relative_pose_from_world_to_cam,
    rotation_angle_deg,
    viewing_direction_cam_to_world,
    viewing_direction_world_to_cam,
)


def level_of(value, bins, levels):
    """Nom du niveau dont l'intervalle [min, max[ contient value ; None si aucun."""
    for (lo, hi), name in zip(bins, levels):
        if lo <= value < hi:
            return name
    return None


def balanced_counts(group_sizes, total, rng):
    """Combien de paires prendre dans chaque groupe (scène) pour en avoir `total`, le plus également possible.

    Plafond « qui monte tout seul » : chaque groupe donne la même part ; un groupe trop petit donne
    tout ce qu'il a et les autres complètent. S'il reste quelques paires à répartir (division non
    exacte), elles vont à des groupes tirés au hasard parmi ceux qui en ont encore.
    """
    sizes = np.asarray(group_sizes, int)
    total = min(total, int(sizes.sum()))
    cap = 0
    while np.minimum(sizes, cap + 1).sum() <= total and cap < sizes.max():
        cap += 1
    counts = np.minimum(sizes, cap)
    extra = total - counts.sum()
    if extra:
        room = np.flatnonzero(sizes > counts)
        counts[rng.choice(room, size=extra, replace=False)] += 1
    return counts


def sample_per_level(candidates, levels, per_level, seed, balance_scenes=False):
    """Tire au hasard au plus per_level paires par niveau (graine fixe -> toujours le même tirage).

    balance_scenes=True : répartit les paires entre les scènes le plus également possible
    (voir balanced_counts) au lieu d'un tirage proportionnel au nombre de candidates par scène.
    """
    rng = np.random.default_rng(seed)
    chosen = []
    for name in levels:
        sub = candidates[candidates["level"] == name]
        if not balance_scenes:
            take = min(per_level, len(sub))
            idx = np.sort(rng.choice(len(sub), size=take, replace=False))
            chosen.append(sub.iloc[idx])
            continue
        groups = [g for _, g in sub.groupby("scene", sort=True)]
        counts = balanced_counts([len(g) for g in groups], per_level, rng)
        for g, n in zip(groups, counts):
            chosen.append(g.iloc[np.sort(rng.choice(len(g), size=n, replace=False))])
    return pd.concat(chosen, ignore_index=True)


# --------------------------------------------------------------------------- ETH3D

def eth3d_candidates(images, scene, bins, levels, min_covisible, min_overlap=0.0, max_rotation_deg=180.0):
    """Paires candidates d'une scène ETH3D (images = sortie de eth3d.load_scene).

    Recouvrement : n_covisible = nombre de points 3D COLMAP vus par les deux images ;
    overlap = n_covisible / (points vus par l'image qui en voit le moins). Il faut les deux seuils.
    max_rotation_deg écarte les paires où une photo a été prise penchée (rotation de ~90° autour de
    l'axe de visée alors que les directions de visée sont proches) : les réseaux de neurones ne sont
    pas faits pour ça, SIFT si, ce qui fausserait la comparaison.
    Les poses ETH3D sont monde -> caméra.
    """
    rows = []
    for a, b in combinations(images, 2):
        view_angle = angle_between_deg(viewing_direction_world_to_cam(a["R"]), viewing_direction_world_to_cam(b["R"]))
        level = level_of(view_angle, bins, levels)
        if level is None:
            continue
        n_covisible = len(np.intersect1d(a["point3d_ids"], b["point3d_ids"]))
        overlap = n_covisible / min(len(a["point3d_ids"]), len(b["point3d_ids"]))
        if n_covisible < min_covisible or overlap < min_overlap:
            continue
        R_rel, t_rel = relative_pose_from_world_to_cam(a["R"], a["t"], b["R"], b["t"])
        rotation = rotation_angle_deg(R_rel)
        if rotation > max_rotation_deg:
            continue
        rows.append({
            "dataset": "eth3d", "scene": scene, "image1": a["path"], "image2": b["path"], "level": level,
            "view_angle_deg": view_angle, "rotation_deg": rotation,
            "baseline": float(np.linalg.norm(t_rel)), "overlap": overlap,
            "n_covisible": n_covisible,
        })
    return rows


# --------------------------------------------------------------------------- C3VD

def c3vd_keyframes(poses, min_mm, min_deg):
    """Indices des images gardées : chacune a bougé d'au moins min_mm OU tourné d'au moins min_deg
    par rapport à la dernière gardée. Supprime les quasi-doublons des phases où la caméra est immobile."""
    keep = [0]
    for i in range(1, len(poses)):
        last = poses[keep[-1]]
        R_rel, t_rel = relative_pose_from_cam_to_world(last, poses[i])
        if np.linalg.norm(t_rel) >= min_mm or rotation_angle_deg(R_rel) >= min_deg:
            keep.append(i)
    return keep


def c3vd_overlap(depth1, depth2, K, R, t, step=8):
    """Part de l'image 1 visible dans l'image 2 (0 à 1), avec la profondeur et la pose de vérité terrain.

    depth1, depth2 : profondeurs (mm, NaN = pas de mesure) dans les images pinhole corrigées, de K.
    (R, t) : pose relative caméra 1 -> caméra 2. On prend un pixel sur `step` dans l'image 1, on le
    remonte en 3D, on le déplace dans la caméra 2 et on regarde s'il tombe dans l'image 2 sur un
    pixel valide (devant la caméra, dans le champ, hors des coins noirs).
    Limite : les occlusions (plis du côlon qui cachent une zone) ne sont pas prises en compte.
    """
    h, w = depth1.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth1[v, u]
    valid = np.isfinite(z)
    if not valid.any():
        return 0.0
    u, v, z = u[valid], v[valid], z[valid]
    X1 = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    X2 = X1 @ np.asarray(R).T + np.asarray(t).reshape(3)
    in_front = X2[:, 2] > 0
    u2 = np.full(len(X2), -1)
    v2 = np.full(len(X2), -1)
    u2[in_front] = np.round(K[0, 0] * X2[in_front, 0] / X2[in_front, 2] + K[0, 2]).astype(int)
    v2[in_front] = np.round(K[1, 1] * X2[in_front, 1] / X2[in_front, 2] + K[1, 2]).astype(int)
    inside = in_front & (u2 >= 0) & (u2 < w) & (v2 >= 0) & (v2 < h)
    seen = np.zeros(len(X2), bool)
    seen[inside] = np.isfinite(depth2[v2[inside], u2[inside]])
    return float(seen.mean())


def c3vd_candidates(video_name, poses, image_paths, depths, K, bins, levels, keyframes, min_overlap):
    """Paires candidates d'une vidéo C3VD, entre images clés (keyframes).

    poses : matrices caméra -> monde (mm) ; image_paths[i] : image corrigée i ;
    depths : {indice -> profondeur pinhole (mm)} pour chaque image clé.
    Pose relative de vérité terrain = inv(T2) @ T1 (convention validée à l'étape 2b).
    """
    rows = []
    for i, j in combinations(keyframes, 2):
        R_rel, t_rel = relative_pose_from_cam_to_world(poses[i], poses[j])
        distance = float(np.linalg.norm(t_rel))
        level = level_of(distance, bins, levels)
        if level is None:
            continue
        # recouvrement dans les deux sens, on garde le plus petit : quand la caméra recule, tout ce que
        # voit l'image 1 reste dans l'image 2 (sens 1 -> 2 = 1,0), mais pas l'inverse
        R_back, t_back = relative_pose_from_cam_to_world(poses[j], poses[i])
        overlap = min(c3vd_overlap(depths[i], depths[j], K, R_rel, t_rel),
                      c3vd_overlap(depths[j], depths[i], K, R_back, t_back))
        if overlap < min_overlap:
            continue
        rows.append({
            "dataset": "c3vd", "scene": video_name, "image1": image_paths[i], "image2": image_paths[j],
            "level": level,
            "view_angle_deg": angle_between_deg(viewing_direction_cam_to_world(poses[i]),
                                                viewing_direction_cam_to_world(poses[j])),
            "rotation_deg": rotation_angle_deg(R_rel), "baseline": distance, "overlap": overlap,
            "n_covisible": np.nan,
        })
    return rows
