"""Contrôle de l'échelle de K sur ETH3D : reprojeter les points 3D de COLMAP dans 2 images réduites.

Pour 2 images (scènes différentes), on réduit l'image à image.long_side px et K du même facteur,
puis on projette les points 3D vus par l'image. Si K, la pose et la réduction sont justes, chaque
point tombe sur le détail de l'image qui lui correspond (et sur le point observé par COLMAP).

Sortie : results/figures/checks/eth3d_reprojection_<scène>.png + erreurs dans le terminal.
Usage : python scripts/checks/eth3d_check.py
"""

import cv2
import numpy as np

from posebench.config import REPO_ROOT, load_config
from posebench.datasets.eth3d import list_scenes, load_image_resized, load_scene, read_points3d, resized_shape, scale_points_for_resize

OUT_DIR = REPO_ROOT / "results" / "figures" / "checks"
SCENES = ["courtyard", "office"]  # une scène extérieure, une intérieure


def main():
    cfg = load_config()
    long_side = cfg["image"]["long_side"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes = {p.name: p for p in list_scenes(REPO_ROOT / cfg["eth3d"]["raw_dir"])}
    for name in SCENES:
        scene_dir = scenes[name]
        ids, xyz = read_points3d(scene_dir / "dslr_calibration_undistorted" / "points3D.txt")
        lookup = dict(zip(ids.tolist(), range(len(ids))))
        img_info = load_scene(scene_dir)[0]
        img, K = load_image_resized(img_info, long_side)
        X = xyz[[lookup[i] for i in img_info["point3d_ids"]]]
        Xc = X @ img_info["R"].T + img_info["t"]
        uv = Xc @ K.T
        uv = uv[:, :2] / uv[:, 2:3]
        h, w = img.shape[:2]
        obs = scale_points_for_resize(img_info["points2d"], img_info["width"], img_info["height"], w, h)
        err = np.linalg.norm(uv - obs, axis=1)
        print(f"{name}/{img_info['name']} : {len(X)} points, image {img_info['width']}x{img_info['height']} -> "
              f"{w}x{h}, écart reprojeté/observé médian {np.median(err):.3f} px, 95 % : {np.percentile(err, 95):.3f} px")

        # dessin : points reprojetés (petits disques colorés selon la profondeur) sur l'image réduite
        z = Xc[:, 2]
        t = (z - np.percentile(z, 2)) / (np.percentile(z, 98) - np.percentile(z, 2) + 1e-9)
        colors = cv2.applyColorMap((np.clip(t, 0, 1) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
        canvas = np.hstack([img, img.copy()])
        for (u, v), c in zip(uv, colors[:, 0]):
            cv2.circle(canvas, (int(round(u)) + w, int(round(v))), 2, tuple(int(x) for x in c), -1, cv2.LINE_AA)
        cv2.putText(canvas, "image reduite", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "points 3D COLMAP reprojetes avec K reduit (couleur = profondeur)", (w + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        out = OUT_DIR / f"eth3d_reprojection_{name}.png"
        cv2.imwrite(str(out), canvas)
        print(f"  -> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
