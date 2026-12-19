"""Level-1C minus Level-2A by aridity zone (20 labels per class), balanced accuracy on all
units of a zone pooled over test folds, per assignment of blocks to folds (seeds 2026-2035)."""
import numpy as np, pandas as pd
R = "../results/v6/"
def ba(y, p):
    return np.mean([(p[y == c] == c).mean() for c in np.unique(y)])
out = []
for task in ["lc4", "bare", "lc5"]:
    for s in range(2026, 2036):
        U = pd.read_csv(f"{R}units_cv_s{s}_{task}.csv"); y = U.class_id.values
        E = np.load(f"{R}pred_extra_s{s}_{task}.npz"); C = np.load(f"{R}pred_cv_s{s}_{task}.npz")
        for clf in ["lr", "knn"]:
            for a, b, pair in [("F3_L1C", "F3_S2-FULL", "F3-L1C - F3"), ("F6_L1C", "F6_MULTI", "F6-L1C - F6")]:
                P1 = E[f"{a}|{clf}|20"]; P0 = (C if b == "F6_MULTI" else E)[f"{b}|{clf}|20"]
                for z in U.site.unique():
                    m = (U.site == z).values
                    d = np.mean([ba(y[m], P1[m, r]) - ba(y[m], P0[m, r]) for r in range(P1.shape[1])])
                    out.append(dict(task=task, seed=s, clf=clf, pair=pair, zone=z, diff=d))
o = pd.DataFrame(out)
g = o.groupby(["pair", "task", "clf", "zone"])["diff"].agg(mean="mean", std="std", pos=lambda x: int((x > 0).sum())).reset_index()
g.to_csv("../results/v7/table_l1c_minus_l2a_by_zone.csv", index=False)
print(g.round(3).to_string())
