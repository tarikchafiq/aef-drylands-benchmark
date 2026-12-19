"""RQ4: does the inter-annual embedding change detect degradation / abandonment
better than index differences?

Two evaluations on photo-interpreted change points (changed = 0/1):
  (a) training-free scores: ROC-AUC of aef_dcos, aef_deuc, -dNDVI_p50, -dNDVI_p90,
      -dMSAVI_p50, -dMSAVI_p90, dBSI_p50, with block-bootstrap 95% CI;
  (b) few-shot logistic regression on the 64-D embedding difference vector (dA00..dA63)
      versus the 5 index differences, same paired training draws, spatial-block CV.

Usage:
    python change_task.py change_2018_2023.csv results/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from common import add_blocks, assign_folds, sample_per_class

SCORES = {  # name -> (column, sign) ; sign makes "higher = more likely degraded"
    "AEF cosine dissimilarity": ("aef_dcos", 1),
    "AEF Euclidean distance": ("aef_deuc", 1),
    "-dNDVI p50": ("dNDVI_p50", -1),
    "-dNDVI p90": ("dNDVI_p90", -1),
    "-dMSAVI p50": ("dMSAVI_p50", -1),
    "-dMSAVI p90": ("dMSAVI_p90", -1),
    "dBSI p50": ("dBSI_p50", 1),
}
DA = [f"dA{i:02d}" for i in range(64)]
DIDX = ["dNDVI_p50", "dNDVI_p90", "dMSAVI_p50", "dMSAVI_p90", "dBSI_p50"]


def auc_block_bootstrap(df, col, sign, n_boot=2000, seed=1):
    y = df["changed"].to_numpy()
    s = sign * df[col].to_numpy()
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    blocks = df["block"].unique()
    idx_by_block = {b: np.flatnonzero(df["block"].to_numpy() == b) for b in blocks}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        ii = np.concatenate([idx_by_block[b] for b in pick])
        if len(np.unique(y[ii])) < 2:
            continue
        boots.append(roc_auc_score(y[ii], s[ii]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def few_shot(df, budgets=(2, 5, 10, 20, 50), n_reps=20, n_folds=5, seed=11):
    d = df.rename(columns={"changed": "class_id"})
    d["fold"] = assign_folds(d, n_folds, seed)
    rows = []
    for fold in range(n_folds):
        pool, test = d[d["fold"] != fold], d[d["fold"] == fold]
        if test["class_id"].nunique() < 2:
            continue
        for rep in range(n_reps):
            rng = np.random.default_rng([seed, fold, rep])
            for n in budgets:
                tr = sample_per_class(pool, n, rng)
                if tr is None:
                    continue
                for name, cols in (("AEF difference (64-D)", DA), ("Index differences (5)", DIDX)):
                    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
                    m.fit(tr[cols], tr["class_id"])
                    p = m.predict_proba(test[cols])[:, 1]
                    rows.append(dict(fold=fold, rep=rep, n=n, features=name,
                                     auc=roc_auc_score(test["class_id"], p)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sys.argv[1]).dropna(subset=DA + DIDX + ["aef_dcos", "aef_deuc"])
    df = add_blocks(df.reset_index(drop=True))
    rows = []
    for task, g in list(df.groupby("task")) + [("all", df)]:
        for name, (col, sign) in SCORES.items():
            auc, lo, hi = auc_block_bootstrap(g, col, sign)
            rows.append(dict(task=task, score=name, auc=auc, ci_low=lo, ci_high=hi,
                             n=len(g), n_changed=int(g["changed"].sum())))
    pd.DataFrame(rows).to_csv(out / "change_auc.csv", index=False)
    few_shot(df).to_csv(out / "change_fewshot_runs.csv", index=False)
