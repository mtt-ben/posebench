"""Avant l'étape 5 : reproductibilité (section 7 du plan).

Le cache empêche de recalculer une paire en relançant 02. Ici on force le recalcul de quelques paires
déjà en cache (dans un nouveau programme, donc réseaux rechargés), sans toucher au cache, et on compare :
nombre de matches, écart maximal des points (px), et erreur de pose obtenue (03 : RANSAC, graine fixe).

Usage : python scripts/checks/reproducibility_check.py [--per-level 2] [--methods roma sift]
"""

import argparse

import numpy as np

from posebench.cache import MatchCache
from posebench.config import REPO_ROOT, load_config
from posebench.estimate import evaluate_matches
from posebench.loading import load_pair, read_pairs, subset_per_level
from posebench.matchers import MATCHERS, build_matcher


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=sorted(MATCHERS), choices=sorted(MATCHERS))
    parser.add_argument("--per-level", type=int, default=2, help="paires recalculées par niveau et par dataset")
    args = parser.parse_args()
    cfg = load_config()
    print("méthode       dataset  paires | mêmes nb de matches | écart max des points (px) | écart max d'erreur de pose (deg)")
    for method in args.methods:
        matcher = build_matcher(method, cfg)
        cache = MatchCache(REPO_ROOT / cfg["outputs"]["matches_dir"], matcher.settings())
        for dataset in ["eth3d", "c3vd"]:
            pairs = subset_per_level(read_pairs(cfg, dataset), args.per_level, cfg["seed"])
            pairs = pairs[[cache.exists(p) for p in pairs["pair_id"]]]
            same_n, max_pt, max_pose = 0, 0.0, 0.0
            for _, row in pairs.iterrows():
                data = load_pair(row, cfg)
                old, new = cache.load(row["pair_id"]), matcher.match(data["img1"], data["img2"])
                if len(old["pts1"]) == len(new["pts1"]):
                    same_n += 1
                    if len(old["pts1"]):
                        max_pt = max(max_pt, np.abs(old["pts1"] - new["pts1"]).max(), np.abs(old["pts2"] - new["pts2"]).max())
                else:
                    max_pt = float("nan")  # listes de matches différentes : pas comparables point par point
                e_old = evaluate_matches(old, data, cfg)["pose_error_deg"]
                e_new = evaluate_matches({**new, "time_s": 0.0}, data, cfg)["pose_error_deg"]
                max_pose = max(max_pose, abs(e_old - e_new))
            print(f"{method:13s} {dataset:7s} {len(pairs):6d} | {same_n:8d} / {len(pairs):<8d} | {max_pt:25.6f} | {max_pose:.6f}")


if __name__ == "__main__":
    main()
