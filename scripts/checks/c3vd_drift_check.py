"""Contrôle : le classement et l'écart de domaine dépendent-ils de la dérive de la vérité terrain C3VD ?

Constat de l'étape 6 : dans `trans_t2_c`, l'écart entre vérité terrain et pose PnP grandit avec le
nombre d'images entre les deux vues (dérive probable). On recalcule donc les métriques C3VD sur
trois sous-ensembles et on compare :
- « toutes » : les 450 paires (résultat officiel) ;
- « écart <= N images » : sans les paires dont les deux images sont à plus de N images d'écart ;
- « sans trans_t2_c » : sans la vidéo suspecte.
Aucun recalcul de pose : tout vient de results/poses.csv. Écrit results/tables/c3vd_drift_check.csv.

Usage : python scripts/checks/c3vd_drift_check.py [--max-gap 100] [--lang en]
(en : noms des sous-ensembles en anglais -> results/tables/en/c3vd_drift_check.csv)
"""

import argparse

import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.metrics import summarize
from posebench.plotting import LANGS, lang_dir


def frame_gap(pair_id):
    """'c3vd/scene/0005_0141' -> 136."""
    a, b = pair_id.split("/")[-1].split("_")
    return abs(int(b) - int(a))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gap", type=int, default=100)
    parser.add_argument("--lang", choices=LANGS, default="fr")
    args = parser.parse_args()
    names = {"fr": ["toutes", f"écart <= {args.max_gap} images", "sans trans_t2_c"],
             "en": ["all pairs", f"gap <= {args.max_gap} frames", "without trans_t2_c"]}[args.lang]
    cfg = load_config()
    th = cfg["metrics"]["auc_thresholds"]
    poses = pd.read_csv(REPO_ROOT / cfg["outputs"]["poses_csv"])
    eth = poses[poses["dataset"] == "eth3d"]
    c3 = poses[poses["dataset"] == "c3vd"].copy()
    c3["gap"] = c3["pair_id"].map(frame_gap)
    subsets = dict(zip(names, [c3, c3[c3["gap"] <= args.max_gap], c3[c3["scene"] != "trans_t2_c"]]))
    rows = []
    for name, d in subsets.items():
        for method, g in d.groupby("method"):
            s = summarize(g["pose_error_deg"], g["success"], th)
            e = eth[eth["method"] == method]
            auc_eth = summarize(e["pose_error_deg"], e["success"], th)["auc@10"]
            rows.append({"subset": name, "method": method, "n_pairs": len(g), **{k: s[k] for k in s if k.startswith("auc")},
                         "median_error": s["median_error"], "domain_gap_auc@10": s["auc@10"] - auc_eth})
    out = pd.DataFrame(rows)
    out_dir = lang_dir(REPO_ROOT / cfg["outputs"]["tables_dir"], args.lang)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "c3vd_drift_check.csv", index=False, float_format="%.4f")
    show = out.copy()
    for c in [c for c in show.columns if c.startswith("auc") or c.startswith("domain")]:
        show[c] = (100 * show[c]).round(1)
    order = {m: i for i, m in enumerate(cfg["figures"]["method_order"])}
    show = show.sort_values(["subset", "method"], key=lambda c: c.map(order) if c.name == "method" else c)
    print(show.round(2).to_string(index=False))
    print(f"-> {(out_dir / 'c3vd_drift_check.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
