"""Experiments added in v4 in answer to the internal review.

All runs reuse the RNG design of learning_curves.py (seed 2026, rng = default_rng([seed, t_i, fold, rep]))
so that, within one experiment, every feature set and classifier sees the same training draws.

Experiments (--exp):
  norm      F4 with each averaged 64-d vector renormalised to unit length (F4_NORM), same draws as main.
  f6interp  F6 with an empty quarter filled from the mean of the two adjacent quarters (F6_INTERP), same draws.
  complete  Units with a clear Sentinel-2 observation in all four quarters only (F2, F3, F6, F4).
  buffer    Spatial buffer: training units closer than B km to any test unit are removed (B = 25, 50, 100).
  tuned     Classifiers tuned by inner 3-fold CV on the training draw (lr_cv, knn_cv) and gradient boosting (hgb),
            budgets 10, 20, 50.
  sector    Leave-one-longitude-sector-out transfer (west < 0 deg E <= centre < 20 deg E <= east).
Output: results/v4/runs_<exp>.csv
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from common import (AEF, F2, S2_BANDS, N_REPS, N_FOLDS, FEATURE_SETS, make_classifier, add_blocks,
                    assign_folds, sample_per_class)

F6 = [f"{b}_q{k}" for k in range(1, 5) for b in S2_BANDS] + F2 + \
     ["VV_median", "VV_stdDev", "VH_median", "VH_stdDev", "elev", "slope"]
F6I = [f"{b}_qi{k}" for k in range(1, 5) for b in S2_BANDS] + F2 + \
      ["VV_median", "VV_stdDev", "VH_median", "VH_stdDev", "elev", "slope"]
AN = [f"AN{i:02d}" for i in range(64)]
COLS = dict(FEATURE_SETS, F6_MULTI=F6, F6_INTERP=F6I, F4_NORM=AN)


def clf_factory(name, n, seed):
    if name in ("lr", "knn", "rf"):
        return make_classifier(name, n, seed)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    if name == "lr_cv":
        return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                            {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="balanced_accuracy")
    if name == "knn_cv":
        return GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7]}, cv=cv, scoring="balanced_accuracy")
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, min_samples_leaf=5, random_state=seed)
    raise ValueError(name)


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def evaluate(rows, meta, test_all, pred, group="site"):
    pred = pd.Series(pred, index=test_all.index)
    for g, test in test_all.groupby(group):
        if test["class_id"].nunique() < 2:
            continue
        y, p = test["class_id"].to_numpy(), pred.loc[test.index].to_numpy()
        rows.append(dict(meta, **{group: g}, bal_acc=balanced_accuracy_score(y, p),
                         macro_f1=f1_score(y, p, average="macro", labels=np.unique(y)), n_test=len(test),
                         k_present=int(test["class_id"].nunique())))


def run_cv(df, fsets, clfs, budgets, reps, seed=2026, buffer_km=0.0, tag=""):
    df = add_blocks(df); df["fold"] = assign_folds(df, N_FOLDS, seed)
    rows = []
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        for fold in range(N_FOLDS):
            pool = gt[gt["fold"] != fold]; test_all = gt[gt["fold"] == fold]
            if buffer_km > 0:
                d = haversine_km(pool["lat"].to_numpy(), pool["lon"].to_numpy(),
                                 test_all["lat"].to_numpy(), test_all["lon"].to_numpy()).min(axis=1)
                pool = pool[d >= buffer_km]
            pcs = None
            if "F4_PCA20" in fsets:
                pca = PCA(n_components=20, random_state=0).fit(pool[AEF].to_numpy())
                pcs = (pca.transform(pool[AEF].to_numpy()), pca.transform(test_all[AEF].to_numpy()))
            for rep in range(reps):
                rng = np.random.default_rng([seed, t_i, fold, rep])
                for n in budgets:
                    tr = sample_per_class(pool, n, rng)
                    if tr is None:
                        continue
                    for fs in fsets:
                        if fs == "F4_PCA20":
                            Xtr = pcs[0][pool.index.get_indexer(tr.index)]; Xte = pcs[1]
                        else:
                            Xtr, Xte = tr[COLS[fs]].to_numpy(), test_all[COLS[fs]].to_numpy()
                        for c in clfs:
                            m = clf_factory(c, n, seed + rep).fit(Xtr, tr["class_id"].to_numpy())
                            evaluate(rows, dict(task=task, fold=fold, rep=rep, n=n, featureset=fs, clf=c,
                                                buffer_km=buffer_km, pool=len(pool)), test_all, m.predict(Xte))
        print(f"{tag} {task} done", flush=True)
    return rows


def run_sector(df, fsets, clfs, budgets, reps, seed=7):
    rows = []
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        for s_i, sector in enumerate(["west", "centre", "east"]):
            pool = gt[gt["sector"] != sector]; test_all = gt[gt["sector"] == sector]
            for rep in range(reps):
                rng = np.random.default_rng([seed, t_i, s_i, rep])
                for n in budgets:
                    tr = sample_per_class(pool, n, rng)
                    if tr is None:
                        continue
                    for fs in fsets:
                        for c in clfs:
                            m = clf_factory(c, n, seed + rep).fit(tr[COLS[fs]].to_numpy(), tr["class_id"].to_numpy())
                            pred = m.predict(test_all[COLS[fs]].to_numpy())
                            y = test_all["class_id"].to_numpy()
                            rows.append(dict(task=task, sector=sector, rep=rep, n=n, featureset=fs, clf=c,
                                             bal_acc=balanced_accuracy_score(y, pred), n_test=len(test_all),
                                             k_present=int(test_all["class_id"].nunique())))
        print(f"sector {task} done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--reps", type=int, default=N_REPS)
    a = ap.parse_args()
    import os
    out = Path(os.environ.get("OUTDIR", "../results/v4")); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("../data/analysis_table_v4.csv")
    t0 = time.time(); B = [2, 5, 10, 20, 50]
    if a.exp == "norm":
        rows = run_cv(df, ["F4_AEF", "F4_NORM"], ["lr", "knn", "rf"], B, a.reps, tag="norm")
    elif a.exp == "f6interp":
        rows = run_cv(df, ["F6_MULTI", "F6_INTERP", "F4_AEF"], ["lr", "knn", "rf"], B, a.reps, tag="f6i")
    elif a.exp == "complete":
        rows = run_cv(df[df["complete_seasons"]].reset_index(drop=True),
                      ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"], ["lr", "knn"], B, a.reps, tag="complete")
    elif a.exp == "buffer":
        rows = []
        for bk in (25.0, 50.0, 100.0):
            rows += run_cv(df, ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"], ["lr", "knn"], B,
                           a.reps, buffer_km=bk, tag=f"buffer{bk:.0f}")
    elif a.exp == "tuned":
        rows = run_cv(df, ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"], ["lr_cv", "knn_cv", "hgb"], [10, 20, 50],
                      a.reps, tag="tuned")
    elif a.exp == "sector":
        rows = run_sector(df, ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"], ["lr", "knn"], [5, 20], a.reps)
    else:
        raise SystemExit("unknown experiment")
    pd.DataFrame(rows).to_csv(out / f"runs_{a.exp}.csv", index=False)
    print(f"{a.exp}: {len(rows)} rows, {time.time()-t0:.0f}s")
