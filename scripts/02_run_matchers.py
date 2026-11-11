"""Étape 2 (lourde, GPU) : lance les matchers et met les matches en cache -> results/matches/.

Pour chaque méthode et chaque paire : charge les deux images (src/posebench/loading.py, identique
pour toutes les méthodes), lance le matcher, sauvegarde pts1, pts2, scores et le temps en .npz.
Temps mesuré après synchronisation du GPU ; pic de mémoire GPU enregistré pour chaque paire.
La toute première paire d'une méthode inclut des initialisations (comparer les médianes).
Une paire déjà en cache (mêmes réglages) est sautée : relancer le script ne refait rien, et un
run interrompu reprend là où il s'était arrêté.

Usage :
  python scripts/02_run_matchers.py --methods sift --per-level 5     # 5 paires par niveau et par dataset
  python scripts/02_run_matchers.py                                  # toutes les méthodes, toutes les paires
"""

import argparse
import time

from posebench.cache import MatchCache
from posebench.config import REPO_ROOT, load_config
from posebench.loading import load_pair, read_pairs, subset_per_level
from posebench.matchers import MATCHERS, build_matcher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=sorted(MATCHERS), choices=sorted(MATCHERS))
    parser.add_argument("--datasets", nargs="+", default=["eth3d", "c3vd"], choices=["eth3d", "c3vd"])
    parser.add_argument("--per-level", type=int, default=None,
                        help="nombre de paires par niveau (tirage fixe) ; par défaut : toutes")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    for method in args.methods:
        matcher = build_matcher(method, cfg)
        cache = MatchCache(REPO_ROOT / cfg["outputs"]["matches_dir"], matcher.settings())
        print(f"== {method} -> {cache.dir.relative_to(REPO_ROOT)}")
        for dataset in args.datasets:
            pairs = subset_per_level(read_pairs(cfg, dataset), args.per_level, cfg["seed"])
            n_done = n_skipped = 0
            match_time = 0.0
            start = time.perf_counter()
            for _, row in pairs.iterrows():
                if cache.exists(row["pair_id"]):
                    n_skipped += 1
                    continue
                data = load_pair(row, cfg)
                matcher.reset_peak_memory()
                matcher.synchronize()
                t0 = time.perf_counter()
                result = matcher.match(data["img1"], data["img2"])
                matcher.synchronize()  # GPU : attendre la vraie fin du calcul avant d'arrêter le chrono
                dt = time.perf_counter() - t0  # temps du matching seul (sans lecture des images)
                cache.save(row["pair_id"], result, dt, matcher.peak_memory_mb())
                n_done += 1
                match_time += dt
            mean = f", matching moyen {match_time / n_done:.3f} s/paire" if n_done else ""
            print(f"  {dataset} : {len(pairs)} paires, {n_done} calculées, {n_skipped} déjà en cache, "
                  f"durée totale {time.perf_counter() - start:.1f} s{mean}")


if __name__ == "__main__":
    main()
