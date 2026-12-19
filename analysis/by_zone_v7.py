"""Gap between F4 and the best index set (F1, F2 or F3) by aridity zone. v7: the best set is chosen per
task x classifier x budget x zone on the zone's mean score (not per zone x fold unit, which inflated the baseline).
Unit = zone x fold (repetitions averaged). Usage: python by_zone_v7.py RESULTS_DIR"""
import sys
import numpy as np, pandas as pd
r = pd.read_csv(f"{sys.argv[1]}/learning_curves_runs.csv")
u = r.groupby(["task", "clf", "n", "site", "fold", "featureset"])["bal_acc"].mean().unstack("featureset").reset_index()
IDX = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]
best = u.groupby(["task", "clf", "n", "site"])[IDX].mean().idxmax(axis=1).rename("best_set")
u = u.merge(best.reset_index(), on=["task", "clf", "n", "site"])
u["best_idx"] = [row[row["best_set"]] for _, row in u.iterrows()]
u["gap"] = u["F4_AEF"] - u["best_idx"]; u["gap_f6"] = u["F6_MULTI"] - u["best_idx"]
t = u.groupby(["task", "clf", "n", "site"]).agg(AEF=("F4_AEF", "mean"), best_index=("best_idx", "mean"), best_set=("best_set", "first"),
                                                 gap=("gap", "mean"), gap_sd=("gap", "std"), folds=("gap", "size"),
                                                 gap_f6=("gap_f6", "mean")).reset_index()
t.to_csv(f"{sys.argv[1]}/table_gap_by_zone.csv", index=False)
print(t[(t.n == 20) & (t.clf == "lr")].round(3).to_string())
