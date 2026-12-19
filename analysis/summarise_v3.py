"""v3 statistics: main + extra feature sets, paired contrasts with Wilcoxon (Holm) and
cluster-bootstrap 95% CI over zone x fold units.
Usage: python summarise_v3.py RUNS_CSV [RUNS_CSV ...] --out DIR
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from summarise_stats import holm, rank_biserial

PAIRS = [("F4_AEF", "F1_IDX-ANN"), ("F4_AEF", "F2_IDX-TS"), ("F4_AEF", "F3_S2-FULL"),
         ("F4_AEF", "F6_MULTI"), ("F4_AEF", "F5_AEF+IDX"), ("F4_PCA20", "F3_S2-FULL"),
         ("F4_PCA20", "F6_MULTI"), ("F6_MULTI", "F3_S2-FULL")]

def boot_ci(d, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)]
    return np.percentile(m, [2.5, 97.5])

def main(files, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r = r[r.featureset != "F4_check"]
    curve = (r.groupby(["task", "clf", "featureset", "n"])["bal_acc"]
             .agg(mean="mean", sd="std", runs="size").reset_index())
    curve.to_csv(out / "table_learning_curves.csv", index=False)
    mf1 = r.groupby(["task", "clf", "featureset", "n"])["macro_f1"].mean().reset_index()
    mf1.to_csv(out / "table_macro_f1.csv", index=False)
    unit = r.groupby(["task", "clf", "n", "site", "fold", "featureset"])["bal_acc"].mean().unstack("featureset").reset_index()
    rows = []
    for a, b in PAIRS:
        if a not in unit or b not in unit:
            continue
        for (task, clf), g in unit.groupby(["task", "clf"]):
            blk = []
            for n, gn in g.groupby("n"):
                d = (gn[a] - gn[b]).dropna().to_numpy()
                p = wilcoxon(d).pvalue if len(d) >= 6 and not np.all(d == 0) else np.nan
                lo, hi = boot_ci(d) if len(d) else (np.nan, np.nan)
                blk.append(dict(task=task, clf=clf, contrast=f"{a} - {b}", n=n, units=len(d),
                                mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                                rank_biserial=rank_biserial(d), p_raw=p))
            b_ = pd.DataFrame(blk); ok = b_.p_raw.notna()
            b_.loc[ok, "p_holm"] = holm(b_.loc[ok, "p_raw"])
            rows.append(b_)
    pd.concat(rows, ignore_index=True).to_csv(out / "table_paired_contrasts.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); main(a.files, a.out)
