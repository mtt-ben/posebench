"""Étape 4 : calcule les métriques à partir de results/poses.csv -> results/tables/.

- metrics.csv : par méthode x dataset x niveau (et « all » = tous niveaux) : AUC@5/10/20,
  erreur de pose médiane, taux d'échec, nombre de matches et d'inliers médians, temps et mémoire GPU médians ;
- domain_gap.csv : par méthode, AUC@10 C3VD moins AUC@10 ETH3D (tous niveaux ; négatif = dégradation).

Usage : python scripts/04_metrics.py
"""

import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.metrics import domain_gap, summarize

LEVEL_ORDER = {"easy": 0, "medium": 1, "hard": 2, "all": 3}


def group_summary(df, thresholds):
    s = summarize(df["pose_error_deg"], df["success"], thresholds)
    s.update(median_err_R=df["err_R_deg"].median(), median_err_t=df["err_t_deg"].median(),
             median_matches=df["n_matches"].median(), median_inliers=df["n_inliers"].median(),
             median_time_s=df["match_time_s"].median(), median_gpu_mem_mb=df["gpu_mem_mb"].median())
    return s


def main():
    cfg = load_config()
    thresholds = cfg["metrics"]["auc_thresholds"]
    poses = pd.read_csv(REPO_ROOT / cfg["outputs"]["poses_csv"])
    rows = []
    for (method, dataset), g in poses.groupby(["method", "dataset"]):
        for level, gl in list(g.groupby("level")) + [("all", g)]:
            rows.append({"method": method, "dataset": dataset, "level": level, **group_summary(gl, thresholds)})
    table = pd.DataFrame(rows)
    table = table.sort_values(["dataset", "method", "level"], key=lambda c: c.map(LEVEL_ORDER) if c.name == "level" else c)

    gap_rows = []
    for method, g in table[table["level"] == "all"].groupby("method"):
        scores = dict(zip(g["dataset"], g["auc@10"]))
        if {"eth3d", "c3vd"} <= scores.keys():
            gap_rows.append({"method": method, "auc@10_eth3d": scores["eth3d"], "auc@10_c3vd": scores["c3vd"],
                             "domain_gap_auc@10": domain_gap(scores["c3vd"], scores["eth3d"])})
    gaps = pd.DataFrame(gap_rows)

    out_dir = REPO_ROOT / cfg["outputs"]["tables_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "metrics.csv", index=False, float_format="%.4f")
    gaps.to_csv(out_dir / "domain_gap.csv", index=False, float_format="%.4f")

    show = table.copy()
    for c in [c for c in show.columns if c.startswith("auc@")] + ["failure_rate"]:
        show[c] = (show[c] * 100).round(1)  # en %
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("AUC et taux d'échec en %, erreurs en degrés, temps en secondes")
        print(show.round(3).to_string(index=False))
        if len(gaps):
            print("\nÉcart de domaine (AUC@10, en points de %) :")
            print((gaps.set_index("method") * 100).round(1).to_string())
    print(f"\n-> {(out_dir / 'metrics.csv').relative_to(REPO_ROOT)}, {(out_dir / 'domain_gap.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
