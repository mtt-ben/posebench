"""Étape 4 : calcule les métriques à partir de results/poses.csv -> results/tables/.

- metrics.csv : par méthode x dataset x niveau (et « all » = tous niveaux) : AUC@5/10/20,
  erreur de pose médiane, taux d'échec, nombre de matches et d'inliers médians, temps et mémoire GPU médians ;
- domain_gap.csv : par méthode, AUC@10 C3VD moins AUC@10 ETH3D (tous niveaux ; négatif = dégradation) ;
- final_table.csv / final_table.tex : tableau final du rapport (étape 6), en %, degrés, secondes ;
  ordre des méthodes et noms affichés : section `figures` de la config ; meilleure AUC en gras ;
- domain_gap.tex : l'écart de domaine en LaTeX.

Usage : python scripts/04_metrics.py [--lang en]
(en : seulement les tableaux de présentation, en anglais -> results/tables/en/final_table.csv/.tex, domain_gap.tex ;
metrics.csv et domain_gap.csv ne dépendent pas de la langue et ne sont pas réécrits)
"""

import argparse

import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.metrics import domain_gap, summarize
from posebench.plotting import LANGS, lang_dir, level_label

LEVEL_ORDER = {"easy": 0, "medium": 1, "hard": 2, "all": 3}
DATASET_ORDER = ["eth3d", "c3vd"]
# colonnes du tableau final : (colonne de metrics.csv, titre, multiplicateur, décimales)
FINAL_COLUMNS = [("auc@5", "AUC@5°", 100, 1), ("auc@10", "AUC@10°", 100, 1), ("auc@20", "AUC@20°", 100, 1),
                 ("median_error", "Erreur médiane (°)", 1, 2), ("failure_rate", "Échecs (%)", 100, 1),
                 ("median_matches", "Matches", 1, 0), ("median_inliers", "Inliers", 1, 0),
                 ("median_time_s", "Temps (s)", 1, 2)]
# titres en anglais (option --lang en) ; mêmes clés que les titres français
TITLES_EN = {"Erreur médiane (°)": "Median error (°)", "Échecs (%)": "Failures (%)", "Temps (s)": "Time (s)",
             "Niveau": "Level", "Méthode": "Method", "Paires": "Pairs", "Écart": "Gap"}


def title(text, lang):
    """Titre de colonne dans la langue demandée."""
    return TITLES_EN.get(text, text) if lang == "en" else text


def group_summary(df, thresholds):
    s = summarize(df["pose_error_deg"], df["success"], thresholds)
    s.update(median_err_R=df["err_R_deg"].median(), median_err_t=df["err_t_deg"].median(),
             median_matches=df["n_matches"].median(), median_inliers=df["n_inliers"].median(),
             median_time_s=df["match_time_s"].median(), median_gpu_mem_mb=df["gpu_mem_mb"].median())
    return s


def final_table(table, cfg, lang="fr"):
    """Tableau final lisible : unités du rapport, noms affichés, méthodes dans l'ordre de la config."""
    fcfg = cfg["figures"]
    rank = {m: i for i, m in enumerate(fcfg["method_order"])}
    t = table.copy()
    t["_d"] = t["dataset"].map(DATASET_ORDER.index)
    t["_m"] = t["method"].map(rank)
    t["_l"] = t["level"].map(LEVEL_ORDER)
    t = t.sort_values(["_d", "_l", "_m"])
    out = pd.DataFrame({"Dataset": t["dataset"].map(fcfg["dataset_labels"]),
                        title("Niveau", lang): t["level"].map(lambda lv: level_label(cfg, lv, lang)),
                        title("Méthode", lang): t["method"].map(fcfg["method_labels"])})
    for col, name, mult, dec in FINAL_COLUMNS:
        values = (t[col] * mult).round(dec).values
        out[title(name, lang)] = values.astype(int) if dec == 0 else values
    out[title("Paires", lang)] = t["n_pairs"].values
    return out.reset_index(drop=True)


def _tex(text):
    return str(text).replace("%", r"\%").replace("_", r"\_").replace("°", r"$^\circ$")


def final_table_latex(final, lang="fr"):
    """LaTeX (paquet booktabs) : un bloc par dataset et niveau ; meilleure AUC du bloc en gras."""
    auc_cols = [name for col, name, _, _ in FINAL_COLUMNS if col.startswith("auc@")]
    method_col, level_col = title("Méthode", lang), title("Niveau", lang)
    shown = [method_col] + [title(name, lang) for _, name, _, _ in FINAL_COLUMNS]
    decimals = {title(name, lang): dec for _, name, _, dec in FINAL_COLUMNS}
    all_levels = {"fr": "tous", "en": "all"}[lang]
    lines = [r"\begin{tabular}{ll" + "r" * (len(shown) - 1) + "}", r"\toprule",
             " & ".join([level_col] + [_tex(c) for c in shown]) + r" \\"]
    for dataset, gd in final.groupby("Dataset", sort=False):
        lines += [r"\midrule", rf"\multicolumn{{{len(shown) + 1}}}{{l}}{{\textbf{{{dataset}}}}} \\"]
        for level, gl in gd.groupby(level_col, sort=False):
            lines.append(r"\midrule" if level == all_levels else r"\addlinespace")
            best = {c: gl[c].max() for c in auc_cols}
            for i, (_, r) in enumerate(gl.iterrows()):
                cells = [_tex(level) if i == 0 else ""]
                for c in shown:
                    v = r[c]
                    if c == method_col:
                        cells.append(_tex(v))
                        continue
                    txt = f"{v:.{decimals[c]}f}" if decimals[c] else f"{v:.0f}"
                    txt = txt.replace(".", ",") if lang == "fr" else txt
                    cells.append(rf"\textbf{{{txt}}}" if c in best and v == best[c] else txt)
                lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def domain_gap_latex(gaps, cfg, lang="fr"):
    fcfg = cfg["figures"]
    g = gaps.set_index("method").loc[[m for m in fcfg["method_order"] if m in set(gaps["method"])]]
    sep = "," if lang == "fr" else "."
    fmt = lambda v: f"{100 * v:.1f}".replace(".", sep)  # noqa: E731
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             title("Méthode", lang) + r" & AUC@10$^\circ$ ETH3D & AUC@10$^\circ$ C3VD & " + title("Écart", lang)
             + r" \\", r"\midrule"]
    for m, r in g.iterrows():
        lines.append(f"{_tex(fcfg['method_labels'][m])} & {fmt(r['auc@10_eth3d'])} & {fmt(r['auc@10_c3vd'])} & "
                     f"{fmt(r['domain_gap_auc@10'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, default="fr", help="langue des tableaux de présentation")
    lang = parser.parse_args().lang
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
    if lang != "fr":  # tableaux de présentation seulement, dans results/tables/en/
        out_dir = lang_dir(out_dir, lang)
        out_dir.mkdir(parents=True, exist_ok=True)
        final = final_table(table, cfg, lang)
        final.to_csv(out_dir / "final_table.csv", index=False)
        (out_dir / "final_table.tex").write_text(final_table_latex(final, lang), encoding="utf-8")
        if len(gaps):
            (out_dir / "domain_gap.tex").write_text(domain_gap_latex(gaps, cfg, lang), encoding="utf-8")
        print(f"-> {out_dir.relative_to(REPO_ROOT)}/ : final_table.csv/.tex, domain_gap.tex")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "metrics.csv", index=False, float_format="%.4f")
    gaps.to_csv(out_dir / "domain_gap.csv", index=False, float_format="%.4f")
    final = final_table(table, cfg)
    final.to_csv(out_dir / "final_table.csv", index=False)
    (out_dir / "final_table.tex").write_text(final_table_latex(final), encoding="utf-8")
    if len(gaps):
        (out_dir / "domain_gap.tex").write_text(domain_gap_latex(gaps, cfg), encoding="utf-8")

    show = table.copy()
    for c in [c for c in show.columns if c.startswith("auc@")] + ["failure_rate"]:
        show[c] = (show[c] * 100).round(1)  # en %
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("AUC et taux d'échec en %, erreurs en degrés, temps en secondes")
        print(show.round(3).to_string(index=False))
        if len(gaps):
            print("\nÉcart de domaine (AUC@10, en points de %) :")
            print((gaps.set_index("method") * 100).round(1).to_string())
    print(f"\n-> {(out_dir).relative_to(REPO_ROOT)}/ : metrics.csv, domain_gap.csv/.tex, final_table.csv/.tex")


if __name__ == "__main__":
    main()
