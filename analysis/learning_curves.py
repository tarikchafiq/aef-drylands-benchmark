"""RQ1–RQ2: label-efficiency learning curves under spatial-block cross-validation.

Usage:
    python learning_curves.py features_2023.csv results/
Writes results/learning_curves_runs.csv (one row per site x fold x rep x budget x
feature set x classifier). Training draws are paired: for a given (site, fold, rep,
budget) the SAME points are used for every feature set and classifier, so
differences between feature sets are paired comparisons.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from common import (FEATURE_SETS, BUDGETS, N_REPS, N_FOLDS, CLASSIFIERS,
                    make_classifier, add_blocks, assign_folds, sample_per_class)


def run(features_csv: str, out_dir: str, budgets=BUDGETS, n_reps=N_REPS,
        classifiers=CLASSIFIERS, seed=2026, tasks=None, tag="", block_km=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_csv)
    needed = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    before = len(df)
    df = df.dropna(subset=needed).reset_index(drop=True)
    print(f"rows: {before} -> {len(df)} after dropping missing features")
    if tasks:
        df = df[df["task"].isin(tasks)].reset_index(drop=True)
    df = add_blocks(df, block_km) if block_km else add_blocks(df)
    df["fold"] = assign_folds(df, N_FOLDS, seed)

    rows, skipped = [], []
    t0 = time.time()
    # Training pools all sites of a task (fold k = union of the sites' k-th block folds);
    # accuracy is computed per site on the held-out fold, giving site x fold units.
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        for fold in range(N_FOLDS):
            train_pool = gt[gt["fold"] != fold]
            test_all = gt[gt["fold"] == fold]
            for rep in range(n_reps):
                rng = np.random.default_rng([seed, t_i, fold, rep])
                for n in budgets:
                    tr = sample_per_class(train_pool, n, rng)
                    if tr is None:
                        skipped.append((task, fold, f"n={n} unavailable"))
                        continue
                    for fs, cols in FEATURE_SETS.items():
                        for clf_name in classifiers:
                            clf = make_classifier(clf_name, n, seed + rep)
                            clf.fit(tr[cols].to_numpy(), tr["class_id"].to_numpy())
                            pred_all = pd.Series(clf.predict(test_all[cols].to_numpy()), index=test_all.index)
                            for site, test in test_all.groupby("site"):
                                if test["class_id"].nunique() < 2:
                                    continue
                                y = test["class_id"].to_numpy()
                                pred = pred_all.loc[test.index].to_numpy()
                                rows.append(dict(
                                    site=site, task=task, fold=fold, rep=rep, n=n,
                                    featureset=fs, clf=clf_name,
                                    bal_acc=balanced_accuracy_score(y, pred),
                                    macro_f1=f1_score(y, pred, average="macro", labels=np.unique(y)),
                                    n_test=len(test)))
        print(f"{task}: done ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    res.to_csv(out / f"learning_curves_runs{tag}.csv", index=False)
    pd.DataFrame(skipped, columns=["task", "fold", "reason"]).drop_duplicates() \
        .to_csv(out / f"learning_curves_skipped{tag}.csv", index=False)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("features"); ap.add_argument("out")
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clf", nargs="*", default=CLASSIFIERS)
    ap.add_argument("--reps", type=int, default=N_REPS); ap.add_argument("--tag", default="")
    ap.add_argument("--block_km", type=float, default=None)
    a = ap.parse_args()
    run(a.features, a.out, n_reps=a.reps, classifiers=a.clf, tasks=a.tasks, tag=a.tag, block_km=a.block_km)
