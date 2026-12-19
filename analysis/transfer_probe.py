"""RQ3 (cross-site transfer) and RQ5 (what the embeddings encode of NDVI/MSAVI).

Usage:
    python transfer_probe.py features_2023.csv results/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold

from common import (FEATURE_SETS, BUDGETS, N_REPS, AEF, CLASSIFIERS,
                    make_classifier, add_blocks, sample_per_class)


def transfer(df, budgets=BUDGETS, n_reps=N_REPS, classifiers=CLASSIFIERS, seed=7):
    """Leave-one-site-out within each task: train on the other sites, test on the held-out site."""
    rows = []
    for task, gt in df.groupby("task"):
        sites = sorted(gt["site"].unique())
        if len(sites) < 2:
            continue
        for target in sites:
            source = gt[gt["site"] != target]
            test = gt[gt["site"] == target]
            for rep in range(n_reps):
                rng = np.random.default_rng([seed, rep, sites.index(target)])
                for n in budgets:
                    tr = sample_per_class(source, n, rng)
                    if tr is None:
                        continue
                    for fs, cols in FEATURE_SETS.items():
                        for c in classifiers:
                            m = make_classifier(c, n, seed + rep)
                            m.fit(tr[cols].to_numpy(), tr["class_id"].to_numpy())
                            p = m.predict(test[cols].to_numpy())
                            rows.append(dict(task=task, target_site=target, rep=rep, n=n,
                                             featureset=fs, clf=c,
                                             bal_acc=balanced_accuracy_score(test["class_id"], p)))
    return pd.DataFrame(rows)


def probe(df, targets=("NDVI_ann", "MSAVI_ann", "BSI_ann", "NDMI_ann")):
    """Linear probe: how much of each index is linearly recoverable from the 64-D embedding,
    under spatial-block CV (out-of-block R2)."""
    rows = []
    X = df[AEF].to_numpy()
    groups = df["block"].to_numpy()
    k = min(5, len(np.unique(groups)))
    for t in targets:
        y = df[t].to_numpy()
        pred = np.full_like(y, np.nan, dtype=float)
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            m = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        rows.append(dict(target=t, r2_spatial_cv=r2_score(y, pred), n=len(y)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sys.argv[1])
    cols = sorted({c for v in FEATURE_SETS.values() for c in v})
    df = add_blocks(df.dropna(subset=cols).reset_index(drop=True))
    transfer(df).to_csv(out / "transfer_runs.csv", index=False)
    probe(df).to_csv(out / "probe_r2.csv", index=False)
