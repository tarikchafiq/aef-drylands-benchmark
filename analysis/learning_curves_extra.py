"""Additional feature sets on the SAME paired draws as learning_curves.py.

F6_MULTI : S2 seasonal medians (4 quarters x 10 bands; empty quarter filled with the annual
           median) + F2 index statistics + S1 VV/VH annual median and std (dB) + SRTM
           elevation and slope = 66 dimensions.
F4_PCA20 : AEF reduced to 20 principal components; PCA fitted, per fold, on the unlabelled
           training pool only, then applied to training draws and test units.
F4_check : F4 recomputed, to verify that the draws are identical to the main run.

The RNG sequence and table order replicate learning_curves.run exactly.
Usage: python learning_curves_extra.py TABLE OUT --tasks lc5 bare --clf lr knn rf --tag _x
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
from common import (AEF, F2, S2_BANDS, BUDGETS, N_REPS, N_FOLDS, CLASSIFIERS, FEATURE_SETS,
                    make_classifier, add_blocks, assign_folds, sample_per_class)

F6 = [f"{b}_q{k}" for k in range(1, 5) for b in S2_BANDS] + F2 + \
     ["VV_median", "VV_stdDev", "VH_median", "VH_stdDev", "elev", "slope"]
PCS = [f"PC{i:02d}" for i in range(1, 21)]

def run(table, out, tasks, classifiers, n_reps, tag, fsets, budgets=BUDGETS, seed=2026, stable_only=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(table)
    if tasks:
        df = df[df["task"].isin(tasks)].reset_index(drop=True)
    if stable_only:
        df = df[df["Segment_Type"] == 0].reset_index(drop=True)
    df = add_blocks(df); df["fold"] = assign_folds(df, N_FOLDS, seed)
    rows, t0 = [], time.time()
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        for fold in range(N_FOLDS):
            train_pool = gt[gt["fold"] != fold]
            test_all = gt[gt["fold"] == fold]
            pca = PCA(n_components=20, random_state=0).fit(train_pool[AEF].to_numpy())
            pcs_pool = pd.DataFrame(pca.transform(train_pool[AEF].to_numpy()), index=train_pool.index, columns=PCS)
            pcs_test = pd.DataFrame(pca.transform(test_all[AEF].to_numpy()), index=test_all.index, columns=PCS)
            for rep in range(n_reps):
                rng = np.random.default_rng([seed, t_i, fold, rep])
                for n in budgets:
                    tr = sample_per_class(train_pool, n, rng)
                    if tr is None:
                        continue
                    for fs in fsets:
                        if fs == "F4_PCA20":
                            Xtr, Xte = pcs_pool.loc[tr.index].to_numpy(), pcs_test.to_numpy()
                        else:
                            cols = F6 if fs == "F6_MULTI" else FEATURE_SETS.get(fs, AEF)
                            Xtr, Xte = tr[cols].to_numpy(), test_all[cols].to_numpy()
                        for c in classifiers:
                            m = make_classifier(c, n, seed + rep).fit(Xtr, tr["class_id"].to_numpy())
                            pred_all = pd.Series(m.predict(Xte), index=test_all.index)
                            ya = test_all["class_id"].to_numpy(); pa = pred_all.to_numpy()
                            rows.append(dict(site="ALL", task=task, fold=fold, rep=rep, n=n, featureset=fs, clf=c,
                                             bal_acc=balanced_accuracy_score(ya, pa),
                                             macro_f1=f1_score(ya, pa, average="macro", labels=np.unique(ya)),
                                             n_test=len(test_all)))
                            for site, test in test_all.groupby("site"):
                                if test["class_id"].nunique() < 2:
                                    continue
                                y = test["class_id"].to_numpy(); p = pred_all.loc[test.index].to_numpy()
                                rows.append(dict(site=site, task=task, fold=fold, rep=rep, n=n, featureset=fs, clf=c,
                                                 bal_acc=balanced_accuracy_score(y, p),
                                                 macro_f1=f1_score(y, p, average="macro", labels=np.unique(y)),
                                                 n_test=len(test)))
        print(f"{task}: done ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out / f"learning_curves_runs{tag}.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table"); ap.add_argument("out")
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clf", nargs="*", default=CLASSIFIERS)
    ap.add_argument("--reps", type=int, default=N_REPS); ap.add_argument("--tag", default="")
    ap.add_argument("--fsets", nargs="*", default=["F6_MULTI", "F4_PCA20"])
    ap.add_argument("--stable_only", action="store_true")
    a = ap.parse_args()
    run(a.table, a.out, a.tasks, a.clf, a.reps, a.tag, a.fsets, stable_only=a.stable_only)
