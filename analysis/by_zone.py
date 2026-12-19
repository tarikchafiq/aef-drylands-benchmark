"""Gap AEF vs strongest index-only set (F1, F2 or F3, chosen per task x clf x n on pooled means) by aridity zone.
Unit = zone x fold (reps averaged). Usage: python by_zone.py ../results/final"""
import sys
import numpy as np, pandas as pd
r = pd.read_csv(f"{sys.argv[1]}/learning_curves_runs.csv")
u = r.groupby(["task", "clf", "n", "site", "fold", "featureset"])["bal_acc"].mean().unstack("featureset").reset_index()
u["best_idx"] = u[["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]].max(axis=1)
u["gap"] = u["F4_AEF"] - u["best_idx"]
if "F6_MULTI" in u:
    u["gap_f6"] = u["F6_MULTI"] - u["best_idx"]
t = u.groupby(["task", "clf", "n", "site"]).agg(AEF=("F4_AEF", "mean"), best_index=("best_idx", "mean"),
                                                 gap=("gap", "mean"), gap_sd=("gap", "std"), folds=("gap", "size"),
                                                 gap_f6=("gap_f6", "mean")).reset_index()
t.to_csv(f"{sys.argv[1]}/table_gap_by_zone.csv", index=False)
print(t[(t.n.isin([5, 20])) & (t.clf == "lr")].round(3).to_string())
