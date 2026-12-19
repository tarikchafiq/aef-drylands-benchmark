"""v5: predictions saved per unit for a hierarchical spatial-block bootstrap, plus a location/climate
context baseline (F6_CTX = F6 + latitude, longitude, aridity index).

cv       : same tables, seeds and draws as learning_curves_extra.run (main runs), logistic regression and
           k-nearest neighbours; saves predictions[unit, rep] for every task x n x feature set x classifier.
transfer : same draws as transfer_probe / transfer_extra (seed 7, rng [seed, rep, zone index]), n = 20,
           saves predictions on the held-out zone.
Output: results/v5/pred_<exp>_<task>.npz and units_<exp>_<task>.csv
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from common import AEF, FEATURE_SETS, N_FOLDS, N_REPS, BUDGETS, make_classifier, add_blocks, assign_folds, sample_per_class
from learning_curves_extra import F6, PCS

F6C = F6 + ["lat", "lon", "ai"]
COLS = dict(FEATURE_SETS, F6_MULTI=F6, F6_CTX=F6C)
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F6_CTX", "F4_AEF", "F4_PCA20"]
CLF = ["lr", "knn"]
OUT = Path("../results/v5"); OUT.mkdir(parents=True, exist_ok=True)


def cv(table, tasks, seed=2026):
    df = pd.read_csv(table); df = df[df["task"].isin(tasks)].reset_index(drop=True)
    df = add_blocks(df); df["fold"] = assign_folds(df, N_FOLDS, seed)
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        t0 = time.time()
        pos = {ix: i for i, ix in enumerate(gt.index)}
        P = {(fs, c, n): np.full((len(gt), N_REPS), -1, np.int8) for fs in FS for c in CLF for n in BUDGETS}
        for fold in range(N_FOLDS):
            pool, test = gt[gt["fold"] != fold], gt[gt["fold"] == fold]
            rows = np.array([pos[i] for i in test.index])
            pca = PCA(n_components=20, random_state=0).fit(pool[AEF].to_numpy())
            pp = pd.DataFrame(pca.transform(pool[AEF].to_numpy()), index=pool.index, columns=PCS)
            pt = pca.transform(test[AEF].to_numpy())
            for rep in range(N_REPS):
                rng = np.random.default_rng([seed, t_i, fold, rep])
                for n in BUDGETS:
                    tr = sample_per_class(pool, n, rng)
                    if tr is None:
                        continue
                    for fs in FS:
                        if fs == "F4_PCA20":
                            Xtr, Xte = pp.loc[tr.index].to_numpy(), pt
                        else:
                            Xtr, Xte = tr[COLS[fs]].to_numpy(), test[COLS[fs]].to_numpy()
                        for c in CLF:
                            m = make_classifier(c, n, seed + rep).fit(Xtr, tr["class_id"].to_numpy())
                            P[(fs, c, n)][rows, rep] = m.predict(Xte)
        np.savez_compressed(OUT / f"pred_cv_{task}.npz", **{f"{fs}|{c}|{n}": v for (fs, c, n), v in P.items()})
        gt[["Glance_ID", "class_id", "site", "fold", "block", "lat", "lon"]].to_csv(OUT / f"units_cv_{task}.csv", index=False)
        print(f"cv {task} {time.time()-t0:.0f}s", flush=True)


def transfer(table, n=20, seed=7):
    df = add_blocks(pd.read_csv(table))
    for task, gt in df.groupby("task"):
        sites = sorted(gt["site"].unique()); P = {}; U = []
        for target in sites:
            source, test = gt[gt["site"] != target], gt[gt["site"] == target]
            pca = PCA(n_components=20, random_state=0).fit(source[AEF].to_numpy())
            ps = pd.DataFrame(pca.transform(source[AEF].to_numpy()), index=source.index, columns=PCS)
            pt = pca.transform(test[AEF].to_numpy())
            for rep in range(N_REPS):
                rng = np.random.default_rng([seed, rep, sites.index(target)])
                for nn in (5, 20, 50):                      # consume the RNG as transfer_probe does
                    tr = sample_per_class(source, nn, rng)
                    if nn != n or tr is None:
                        continue
                    for fs in FS:
                        Xtr, Xte = (ps.loc[tr.index].to_numpy(), pt) if fs == "F4_PCA20" else (tr[COLS[fs]].to_numpy(), test[COLS[fs]].to_numpy())
                        for c in CLF:
                            k = (target, fs, c)
                            P.setdefault(k, np.full((len(test), N_REPS), -1, np.int8))
                            P[k][:, rep] = make_classifier(c, n, seed + rep).fit(Xtr, tr["class_id"].to_numpy()).predict(Xte)
            U.append(test[["Glance_ID", "class_id", "site", "block"]])
        np.savez_compressed(OUT / f"pred_transfer_{task}.npz", **{f"{t}|{fs}|{c}": v for (t, fs, c), v in P.items()})
        pd.concat(U).to_csv(OUT / f"units_transfer_{task}.csv", index=False)
        print(f"transfer {task} done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        cv("../data/analysis_table_v2_f6.csv", ["lc4"]); cv("../data/analysis_table_f6.csv", ["lc5", "bare"])
    else:
        transfer("../data/analysis_table_v2_f6.csv")
