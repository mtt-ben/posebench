"""Corrige la distorsion de toutes les vidéos C3VD une fois pour toutes.

Pour chaque vidéo de c3vd.raw_dir : images pinhole carrées (côté image.long_side, champ
c3vd.undistort_fov_deg) dans c3vd.processed_dir/<vidéo>/NNNN.png, plus K.txt.
Les images déjà présentes sont sautées. data/raw/ n'est jamais modifié.

Usage : python scripts/01b_undistort_c3vd.py
"""

import cv2
import numpy as np

from posebench.config import REPO_ROOT, load_config
from posebench.datasets.c3vd import list_videos, load_video
from posebench.datasets.c3vd_undistort import build_undistort_maps, load_omni_calibration, undistort_image


def main():
    cfg = load_config()
    c3vd_cfg = cfg["c3vd"]
    calib = load_omni_calibration(REPO_ROOT / c3vd_cfg["calibration"])
    map_x, map_y, K = build_undistort_maps(calib, cfg["image"]["long_side"], c3vd_cfg["undistort_fov_deg"])

    videos = list_videos(REPO_ROOT / c3vd_cfg["raw_dir"])
    print(f"{len(videos)} vidéo(s) trouvée(s)")
    for video_dir in videos:
        video = load_video(video_dir)
        out_dir = REPO_ROOT / c3vd_cfg["processed_dir"] / video["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_dir / "K.txt", K)
        n_done = 0
        for path in video["images"]:
            out_path = out_dir / f"{path.name.split('_')[0]}.png"
            if out_path.exists():
                continue
            cv2.imwrite(str(out_path), undistort_image(cv2.imread(str(path)), map_x, map_y))
            n_done += 1
        print(f"  {video['name']} : {len(video['images'])} images, {n_done} corrigées maintenant -> {out_dir}")


if __name__ == "__main__":
    main()
