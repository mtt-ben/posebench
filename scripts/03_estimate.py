"""Étape 3 (rapide, CPU) : estime les poses à partir des matches en cache -> results/poses.csv.

Pour chaque méthode et chaque paire en cache : matrice essentielle + RANSAC + recoverPose
(estimate.py, mêmes réglages pour tous), puis erreurs de rotation et de direction de translation
(degrés) par rapport à la vérité terrain. Une paire ratée (moins de failure.min_matches matches,
ou pas de pose trouvée) compte failure.error_if_failed degrés (180°) pour les deux erreurs.
La graine de RANSAC est remise à `seed` avant chaque paire : les résultats ne dépendent pas de
l'ordre des paires et se reproduisent à l'identique.

Usage : python scripts/03_estimate.py --methods sift --per-level 5
"""

import argparse

import pandas as pd

from posebench.cache import MatchCache, settings_hash
from posebench.config import REPO_ROOT, load_config
from posebench.estimate import evaluate_matches
from posebench.loading import load_gt, read_pairs, subset_per_level
from posebench.matchers import MATCHERS, build_matcher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=sorted(MATCHERS), choices=sorted(MATCHERS))
    parser.add_argument("--datasets", nargs="+", default=["eth3d", "c3vd"], choices=["eth3d", "c3vd"])
    parser.add_argument("--per-level", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    rows = []
    for method in args.methods:
        settings = build_matcher(method, cfg).settings()
        cache = MatchCache(REPO_ROOT / cfg["outputs"]["matches_dir"], settings)
        for dataset in args.datasets:
            pairs = subset_per_level(read_pairs(cfg, dataset), args.per_level, cfg["seed"])
            n_missing = 0
            for _, row in pairs.iterrows():
                if not cache.exists(row["pair_id"]):
                    n_missing += 1
                    continue
                result = evaluate_matches(cache.load(row["pair_id"]), load_gt(row, cfg), cfg)
                rows.append({"pair_id": row["pair_id"], "dataset": dataset, "scene": row["scene"],
                             "level": row["level"], "method": method,
                             "settings": settings_hash(settings), **result})
            if n_missing:
                print(f"  ATTENTION {method} / {dataset} : {n_missing} paires sans matches en cache "
                      f"(lancer 02_run_matchers.py) -> ignorées")
    out = REPO_ROOT / cfg["outputs"]["poses_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    print(f"{len(rows)} lignes -> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
