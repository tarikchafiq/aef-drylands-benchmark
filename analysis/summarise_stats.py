"""Statistics and tables from the raw run files.

- Learning-curve summary: mean and 2.5/97.5 percentiles of balanced accuracy per
  task x classifier x feature set x budget.
- Paired contrasts AEF (F4) vs each baseline: the unit of analysis is the
  site x fold (spatially independent test blocks); repetitions are averaged within
  a unit first, so pseudo-replication is avoided. Wilcoxon signed-rank test across
  units, Holm correction across budgets, matched-pairs rank-biserial effect size.
- Area under the learning curve (ALC) on a log2(n) axis, normalised to [0, 1].
- Crossover budget: smallest n at which the baseline is no longer significantly
  worse than AEF.

Usage:
    python summarise_stats.py results/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(d):
    d = np.asarray(d)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def summarise(res_dir):
    res_dir = Path(res_dir)
    runs = pd.read_csv(res_dir / "learning_curves_runs.csv")

    curve = (runs.groupby(["task", "clf", "featureset", "n"])["bal_acc"]
             .agg(mean="mean", q025=lambda s: s.quantile(.025), q975=lambda s: s.quantile(.975),
                  runs="size").reset_index())
    curve.to_csv(res_dir / "table_learning_curves.csv", index=False)

    unit = (runs.groupby(["task", "clf", "featureset", "n", "site", "fold"])["bal_acc"]
            .mean().reset_index())
    wide = unit.pivot_table(index=["task", "clf", "n", "site", "fold"],
                            columns="featureset", values="bal_acc").reset_index()
    rows = []
    for base in ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F5_AEF+IDX"]:
        for (task, clf), g in wide.groupby(["task", "clf"]):
            block = []
            for n, gn in g.groupby("n"):
                d = (gn["F4_AEF"] - gn[base]).dropna().to_numpy()
                if len(d) < 6 or np.all(d == 0):
                    p = np.nan
                else:
                    p = wilcoxon(d).pvalue
                block.append(dict(task=task, clf=clf, contrast=f"F4_AEF - {base}", n=n,
                                  units=len(d), mean_diff=d.mean() if len(d) else np.nan,
                                  median_diff=np.median(d) if len(d) else np.nan,
                                  rank_biserial=rank_biserial(d), p_raw=p))
            b = pd.DataFrame(block)
            ok = b["p_raw"].notna()
            b.loc[ok, "p_holm"] = holm(b.loc[ok, "p_raw"])
            rows.append(b)
    contrasts = pd.concat(rows, ignore_index=True)
    contrasts.to_csv(res_dir / "table_paired_contrasts.csv", index=False)

    # ALC on log2(n), normalised by the log2 range
    alc_rows = []
    for (task, clf, fs, site, fold), g in unit.groupby(["task", "clf", "featureset", "site", "fold"]):
        g = g.sort_values("n")
        x = np.log2(g["n"].to_numpy())
        if len(x) < 2:
            continue
        alc = _trapz(g["bal_acc"].to_numpy(), x) / (x[-1] - x[0])
        alc_rows.append(dict(task=task, clf=clf, featureset=fs, site=site, fold=fold, alc=alc))
    alc = pd.DataFrame(alc_rows)
    (alc.groupby(["task", "clf", "featureset"])["alc"].agg(["mean", "std", "size"])
        .reset_index().to_csv(res_dir / "table_alc.csv", index=False))

    # Crossover budget vs the strongest index baseline (F2) and the full S2 baseline (F3)
    xo = []
    for (task, clf, contrast), g in contrasts.groupby(["task", "clf", "contrast"]):
        g = g.sort_values("n")
        sig = g[(g["p_holm"] < 0.05) & (g["mean_diff"] > 0)]["n"].tolist()
        nonsig_after = [n for n in g["n"] if n not in sig]
        xo.append(dict(task=task, clf=clf, contrast=contrast,
                       budgets_AEF_significantly_better=sig,
                       first_budget_not_significant=min(nonsig_after) if nonsig_after else None))
    pd.DataFrame(xo).to_csv(res_dir / "table_crossover.csv", index=False)
    return curve, contrasts


if __name__ == "__main__":
    summarise(sys.argv[1])
