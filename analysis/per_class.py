"""Per-class recall (producer's accuracy) and precision at a fixed budget, LR, paired draws.
Usage: python per_class.py ../data/analysis_table.csv ../results 20"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from learning_curves_extra import F6
from common import FEATURE_SETS, N_FOLDS, make_classifier, add_blocks, assign_folds, sample_per_class

def run(src, out, n=20, reps=20, seed=2026):
    df = pd.read_csv(src); df = df[df.task == "lc5"].reset_index(drop=True)
    df = add_blocks(df); df["fold"] = assign_folds(df, N_FOLDS, seed)
    rows = []
    for fold in range(N_FOLDS):
        pool, test = df[df.fold != fold], df[df.fold == fold]
        for rep in range(reps):
            rng = np.random.default_rng([seed, 99, fold, rep])
            tr = sample_per_class(pool, n, rng)
            if tr is None: continue
            for fs in ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF", "F5_AEF+IDX"]:
                cols = F6 if fs == "F6_MULTI" else FEATURE_SETS[fs]
                m = make_classifier("lr", n, seed).fit(tr[cols], tr.class_id)
                p = m.predict(test[cols])
                pr, rc, f1, sup = precision_recall_fscore_support(test.class_id, p, labels=[0,1,2,3,4], zero_division=0)
                for c in range(5):
                    rows.append(dict(fold=fold, rep=rep, featureset=fs, class_id=c, precision=pr[c], recall=rc[c], f1=f1[c], support=sup[c]))
    r = pd.DataFrame(rows); r.to_csv(f"{out}/per_class_runs_n{n}.csv", index=False)
    t = r[r.support > 0].groupby(["class_id", "featureset"])[["recall", "precision", "f1"]].mean().round(3)
    t.to_csv(f"{out}/table_per_class_n{n}.csv"); print(t.unstack("featureset")["f1"])

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
