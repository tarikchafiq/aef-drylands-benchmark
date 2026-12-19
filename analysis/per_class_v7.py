"""Per-class F1 (with 95% CI, corrected resampled t interval) and confusion matrices by aridity zone,
logistic regression, 20 labels per class, same draws as the main runs.
Outputs: results/v4/per_class_f1_ci.csv, results/v4/confusion_by_zone.csv"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, confusion_matrix
from common import FEATURE_SETS, N_FOLDS, make_classifier, add_blocks, assign_folds, sample_per_class
from learning_curves_extra import F6

COLS = dict(FEATURE_SETS, F6_MULTI=F6)
FS = ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"]
N, SEED, REPS = 20, 2026, 20
f1rows, cm = [], {}
for table, tasks, keep in [("../data/analysis_table_v2_f6.csv", ["lc4"], "lc4"),
                           ("../data/analysis_table_f6.csv", ["lc5", "bare"], "lc5")]:
    df = pd.read_csv(table); df = df[df["task"].isin(tasks)].reset_index(drop=True)
    df = add_blocks(df); df["fold"] = assign_folds(df, N_FOLDS, SEED)
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        if task != keep:
            continue
        classes = sorted(gt["class_id"].unique())
        for fold in range(N_FOLDS):
            pool, test = gt[gt["fold"] != fold], gt[gt["fold"] == fold]
            for rep in range(REPS):
                rng = np.random.default_rng([SEED, t_i, fold, rep])
                for n in [2, 5, 10, 20, 50]:          # consume the RNG exactly as the main run
                    tr = sample_per_class(pool, n, rng)
                    if n != N or tr is None:
                        continue
                    for fs in FS:
                        m = make_classifier("lr", n, SEED + rep).fit(tr[COLS[fs]].to_numpy(), tr["class_id"].to_numpy())
                        p = m.predict(test[COLS[fs]].to_numpy()); y = test["class_id"].to_numpy()
                        f = f1_score(y, p, labels=classes, average=None, zero_division=0)
                        for c, v in zip(classes, f):
                            f1rows.append(dict(task=task, featureset=fs, fold=fold, rep=rep, class_id=c, f1=v))
                        for z, idx in test.groupby("site").groups.items():
                            k = (task, fs, z)
                            sel = test.index.get_indexer(idx)
                            cm[k] = cm.get(k, 0) + confusion_matrix(y[sel], p[sel], labels=classes)
        print(task, "done", flush=True)
f = pd.DataFrame(f1rows)
def ci(x):
    J = len(x); m = x.mean(); se = np.sqrt((1 / J + 1 / (N_FOLDS - 1)) * x.var(ddof=1))
    h = stats.t.ppf(0.975, J - 1) * se
    return pd.Series(dict(f1=m, ci_low=max(0, m - h), ci_high=min(1, m + h)))
f.groupby(["task", "featureset", "class_id"])["f1"].apply(ci).unstack().reset_index().to_csv("../results/v7r4/per_class_f1_ci.csv", index=False)
rows = []
for (task, fs, z), mat in cm.items():
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            rows.append(dict(task=task, featureset=fs, zone=z, true=i, pred=j, count=int(mat[i, j])))
pd.DataFrame(rows).to_csv("../results/v7r4/confusion_by_zone.csv", index=False)
print(pd.read_csv("../results/v7r4/per_class_f1_ci.csv").round(3).to_string())
