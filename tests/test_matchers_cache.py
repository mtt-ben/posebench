"""Tests de l'étape 4a : interface des matchers, SIFT, cache des matches, évaluation d'une paire, chargeur."""

import copy

import cv2
import numpy as np
import pytest

from posebench.cache import MatchCache, settings_hash
from posebench.config import REPO_ROOT
from posebench.estimate import evaluate_matches
from posebench.geometry import relative_pose_from_world_to_cam
from posebench.matchers import build_matcher
from posebench.matchers.base import keep_best


def textured_image(seed=0, size=(480, 640)):
    """Image de test texturée (bruit flouté + formes), assez riche pour SIFT."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random(size) * 255).astype(np.uint8), (0, 0), 2.0)
    for _ in range(40):
        c = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
        cv2.circle(img, c, int(rng.integers(5, 30)), int(rng.integers(0, 255)), -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_keep_best_caps_by_score_and_keeps_order():
    pts = np.arange(10, dtype=float).reshape(5, 2)
    scores = np.array([0.1, 0.9, 0.5, 0.9, 0.2])
    p1, p2, s = keep_best(pts, pts + 100, scores, 3)
    np.testing.assert_array_equal(s, [0.9, 0.5, 0.9])          # les 3 meilleurs, dans l'ordre d'origine
    np.testing.assert_array_equal(p1, pts[[1, 2, 3]])
    np.testing.assert_array_equal(p2, pts[[1, 2, 3]] + 100)
    p1, _, s = keep_best(pts, pts, scores, 10)                  # sous le plafond : rien ne change
    assert len(s) == 5


def test_sift_finds_correct_matches_on_shifted_image(config):
    img1 = textured_image()
    H = np.array([[1.0, 0.02, 25.0], [-0.02, 1.0, -12.0], [0, 0, 1]])  # petite rotation + décalage connus
    img2 = cv2.warpPerspective(img1, H, (img1.shape[1], img1.shape[0]))
    out = build_matcher("sift", config).match(img1, img2)
    assert len(out["pts1"]) > 50
    assert len(out["pts1"]) <= config["matching"]["max_matches"]
    assert out["pts1"].shape == out["pts2"].shape == (len(out["scores"]), 2)
    pred = cv2.perspectiveTransform(out["pts1"].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(pred - out["pts2"], axis=1)
    assert np.mean(err < 2.0) > 0.9                            # >90 % des matches au bon endroit
    assert np.all((out["scores"] > 0) & (out["scores"] <= 1))


def test_sift_respects_max_matches_and_handles_blank_image(config):
    cfg = copy.deepcopy(config)
    cfg["matching"]["max_matches"] = 20
    matcher = build_matcher("sift", cfg)
    img = textured_image(1)
    assert len(matcher.match(img, img)["pts1"]) == 20
    blank = np.zeros_like(img)                                  # aucune texture -> aucun match, pas d'erreur
    assert len(matcher.match(blank, img)["pts1"]) == 0


def test_cache_round_trip_and_key_depends_on_settings(tmp_path, config):
    settings = build_matcher("sift", config).settings()
    cache = MatchCache(tmp_path, settings)
    pair_id = "eth3d/scene/A_B"
    assert not cache.exists(pair_id)
    result = {"pts1": np.random.rand(7, 2), "pts2": np.random.rand(7, 2), "scores": np.random.rand(7)}
    cache.save(pair_id, result, 0.25)
    assert cache.exists(pair_id)
    loaded = cache.load(pair_id)
    for k in ["pts1", "pts2", "scores"]:
        np.testing.assert_array_equal(loaded[k], result[k])
    assert loaded["time_s"] == 0.25
    assert (cache.dir / "settings.json").exists()
    # un autre réglage -> un autre dossier : l'ancien résultat n'est pas relu
    cfg = copy.deepcopy(config)
    cfg["matching"]["sift_ratio"] = 0.7
    other = MatchCache(tmp_path, build_matcher("sift", cfg).settings())
    assert other.dir != cache.dir and not other.exists(pair_id)
    # l'empreinte ne dépend pas de l'ordre des clés
    assert settings_hash({"a": 1, "b": 2}) == settings_hash({"b": 2, "a": 1})


def test_evaluate_matches_success_and_failure(scene, config):
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    gt = {"K1": scene["K"], "K2": scene["K"], "R_gt": R_gt, "t_gt": t_gt}
    good = evaluate_matches({"pts1": scene["pts1"], "pts2": scene["pts2"], "time_s": 0.1}, gt, config)
    assert good["success"] and good["pose_error_deg"] < 0.01 and good["n_matches"] == 500
    assert good["pose_error_deg"] == max(good["err_R_deg"], good["err_t_deg"])
    # 3 matches : échec -> 180° pour les deux erreurs (la paire compte, elle n'est pas ignorée)
    bad = evaluate_matches({"pts1": scene["pts1"][:3], "pts2": scene["pts2"][:3], "time_s": 0.1}, gt, config)
    assert not bad["success"]
    assert bad["err_R_deg"] == bad["err_t_deg"] == bad["pose_error_deg"] == config["failure"]["error_if_failed"]


def test_evaluate_matches_is_reproducible(scene, config):
    rng = np.random.default_rng(3)
    pts2 = scene["pts2"] + rng.normal(0, 1.0, scene["pts2"].shape)
    pts2[:150] = rng.uniform([0, 0], [1024, 768], (150, 2))     # 30 % de faux matches : RANSAC compte
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    gt = {"K1": scene["K"], "K2": scene["K"], "R_gt": R_gt, "t_gt": t_gt}
    m = {"pts1": scene["pts1"], "pts2": pts2, "time_s": 0.0, "gpu_mem_mb": 0.0}  # (NaN != NaN)
    a = evaluate_matches(m, gt, config)
    cv2.setRNGSeed(12345)  # un autre appel aléatoire entre les deux ne doit rien changer
    b = evaluate_matches(m, gt, config)
    assert a == b


PAIRS_DIR = REPO_ROOT / "data" / "pairs"


@pytest.mark.skipif(not (PAIRS_DIR / "eth3d.csv").exists() or not (PAIRS_DIR / "c3vd.csv").exists(),
                    reason="paires ou données absentes (data/ non versionné)")
def test_load_pair_on_real_data(config):
    """Sur les vraies paires : images à la bonne taille, K cohérent avec l'image, vérité terrain valide,
    et le même tirage de sous-ensemble à chaque appel."""
    from posebench.geometry import rotation_angle_deg
    from posebench.loading import load_gt, load_pair, read_pairs, subset_per_level

    for dataset in ["eth3d", "c3vd"]:
        pairs = read_pairs(config, dataset)
        sub = subset_per_level(pairs, 2, config["seed"])
        assert sub["pair_id"].tolist() == subset_per_level(pairs, 2, config["seed"])["pair_id"].tolist()
        assert sub["level"].value_counts().to_dict() == {"easy": 2, "medium": 2, "hard": 2}
        row = sub.iloc[0]
        data = load_pair(row, config)
        for img, K in [(data["img1"], data["K1"]), (data["img2"], data["K2"])]:
            h, w = img.shape[:2]
            assert max(h, w) == config["image"]["long_side"]
            assert abs(K[0, 2] - (w - 1) / 2) < 0.05 * w and abs(K[1, 2] - (h - 1) / 2) < 0.05 * h
        # la vérité terrain du chargeur correspond aux chiffres du CSV (rotation, distance pour C3VD)
        assert rotation_angle_deg(data["R_gt"]) == pytest.approx(row["rotation_deg"], abs=1e-3)
        if dataset == "c3vd":
            assert np.linalg.norm(data["t_gt"]) == pytest.approx(row["baseline"], abs=1e-3)
        gt = load_gt(row, config)
        np.testing.assert_allclose(gt["R_gt"], data["R_gt"])
