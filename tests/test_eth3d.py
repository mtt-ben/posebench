"""Tests du chargeur ETH3D (format COLMAP) et de la réduction de l'image et de K."""

import numpy as np
import pytest

from posebench.config import REPO_ROOT, load_config
from posebench.datasets.eth3d import (
    list_scenes,
    load_scene,
    read_points3d,
    resized_shape,
    scale_K_for_resize,
    scale_points_for_resize,
)
from tests.conftest import project, rotation_from_axis_angle


def _write_fake_scene(root, R, t, K_colmap, X, uv_colmap):
    """Petite scène COLMAP écrite à la main : 1 caméra, 1 image, quelques points 3D."""
    from scipy.spatial.transform import Rotation

    calib = root / "scene" / "dslr_calibration_undistorted"
    calib.mkdir(parents=True)
    fx, fy, cx, cy = K_colmap[0, 0], K_colmap[1, 1], K_colmap[0, 2], K_colmap[1, 2]
    (calib / "cameras.txt").write_text(f"# commentaire\n7 PINHOLE 640 480 {fx} {fy} {cx} {cy}\n")
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    obs = " ".join(f"{u:.10f} {v:.10f} {i}" for i, (u, v) in enumerate(uv_colmap))
    obs += " 1.0 2.0 -1"  # observation sans point 3D : doit être ignorée
    (calib / "images.txt").write_text(
        "# commentaire\n"
        f"3 {w:.15f} {x:.15f} {y:.15f} {z:.15f} {t[0]} {t[1]} {t[2]} 7 dslr_images_undistorted/A.JPG\n"
        f"{obs}\n"
    )
    pts = "".join(f"{i} {p[0]} {p[1]} {p[2]} 0 0 0 0.1 3 {i}\n" for i, p in enumerate(X))
    (calib / "points3D.txt").write_text("# commentaire\n" + pts)
    return root / "scene"


def test_load_scene_reads_pose_and_converts_pixels(tmp_path):
    R = rotation_from_axis_angle([0.2, 1.0, -0.3], 25.0)
    t = np.array([0.5, -0.2, 3.0])
    K_colmap = np.array([[500.0, 0, 320.0], [0, 510.0, 240.0], [0, 0, 1]])
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (20, 3))
    uv_colmap = project(K_colmap, R, t, X)  # coordonnées COLMAP (centre du 1er pixel = 0,5)
    scene_dir = _write_fake_scene(tmp_path, R, t, K_colmap, X, uv_colmap)

    (img,) = load_scene(scene_dir)
    np.testing.assert_allclose(img["R"], R, atol=1e-9)
    np.testing.assert_allclose(img["t"], t)
    assert (img["width"], img["height"], img["camera_id"]) == (640, 480, 7)
    assert img["path"] == scene_dir / "images" / "dslr_images_undistorted" / "A.JPG"
    # convention OpenCV : point principal et observations décalés de 0,5 px
    np.testing.assert_allclose(img["K"][:2, 2], [319.5, 239.5])
    np.testing.assert_array_equal(img["point3d_ids"], np.arange(20))
    np.testing.assert_allclose(img["points2d"], uv_colmap - 0.5, atol=1e-8)
    # avec le K converti, la projection tombe exactement sur les observations converties
    ids, xyz = read_points3d(scene_dir / "dslr_calibration_undistorted" / "points3D.txt")
    np.testing.assert_allclose(project(img["K"], img["R"], img["t"], xyz[ids]), img["points2d"], atol=1e-6)
    assert list_scenes(tmp_path) == [scene_dir]


def test_resized_shape_keeps_aspect_ratio():
    assert resized_shape(6208, 4134, 1024) == (1024, 682)
    assert resized_shape(4134, 6208, 1024) == (682, 1024)


def test_scale_K_matches_scaled_points():
    # projeter puis réduire les pixels = projeter avec le K réduit
    K = np.array([[3400.0, 0, 3100.3], [0, 3401.0, 2070.7], [0, 0, 1]])
    X = np.random.default_rng(2).uniform([-2, -2, 5], [2, 2, 10], (50, 3))
    uv = project(K, np.eye(3), np.zeros(3), X)
    K_small = scale_K_for_resize(K, 6208, 4134, 1024, 682)
    uv_small = project(K_small, np.eye(3), np.zeros(3), X)
    np.testing.assert_allclose(scale_points_for_resize(uv, 6208, 4134, 1024, 682), uv_small, atol=1e-9)
    # coins de l'image : le bord gauche du 1er pixel (-0,5) reste à -0,5 après réduction
    np.testing.assert_allclose(scale_points_for_resize([[-0.5, -0.5], [6207.5, 4133.5]], 6208, 4134, 1024, 682),
                               [[-0.5, -0.5], [1023.5, 681.5]])


ETH3D_DIR = REPO_ROOT / load_config()["eth3d"]["raw_dir"]


@pytest.mark.skipif(not ETH3D_DIR.exists(), reason="ETH3D absent (data/ non versionné)")
def test_real_eth3d_reprojection_is_subpixel():
    """Sur les vraies données : les points 3D reprojetés retombent sur les points observés par COLMAP,
    en pleine résolution et après réduction de l'image et de K (2 images de 2 scènes)."""
    long_side = load_config()["image"]["long_side"]
    for scene_dir in list_scenes(ETH3D_DIR)[:2]:
        ids, xyz = read_points3d(scene_dir / "dslr_calibration_undistorted" / "points3D.txt")
        lookup = dict(zip(ids.tolist(), range(len(ids))))
        for img in load_scene(scene_dir)[:2]:
            X = xyz[[lookup[i] for i in img["point3d_ids"]]]
            err_full = np.linalg.norm(project(img["K"], img["R"], img["t"], X) - img["points2d"], axis=1)
            new_w, new_h = resized_shape(img["width"], img["height"], long_side)
            K_small = scale_K_for_resize(img["K"], img["width"], img["height"], new_w, new_h)
            obs_small = scale_points_for_resize(img["points2d"], img["width"], img["height"], new_w, new_h)
            err_small = np.linalg.norm(project(K_small, img["R"], img["t"], X) - obs_small, axis=1)
            assert len(X) > 500
            assert np.median(err_full) < 1.5  # px, pleine résolution (~6000 px de large)
            assert np.median(err_small) < 0.3  # px, image réduite à 1024 px
