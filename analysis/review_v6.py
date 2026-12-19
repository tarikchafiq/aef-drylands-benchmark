"""v6 analyses (second independent review of v5).

cv      : the whole cross-validation repeated over several random assignments of 25 km blocks to five folds,
          with models refitted for every draw (logistic regression and k-nearest neighbours, all budgets,
          20 repetitions). All three tasks share ONE block grid (equirectangular at the mean latitude of the
          five-class + binary table, as in the main runs) and one assignment per seed, so the four-class task
          now uses the same folds as the two other tasks. Assignment seed 2026 reproduces the main runs of the
          binary and five-class tasks.
sector  : leave-one-longitude-sector-out transfer (west < 0 E <= centre < 20 E <= east), n = 20, same draws as
          review_v4.run_sector (seed 7, rng [seed, task index, sector index, rep], budgets 5 then 20 consumed),
          with predictions saved for every held-out unit.
Output  : results/v6/pred_cv_s<seed>_<task>.npz, units_v6_<task>.csv (fold columns fold_s<seed>),
          results/v6/pred_sector_<task>.npz, units_sector_<task>.csv
Usage   : python review_v6.py cv 2026 2027 ...   |   python review_v6.py sector
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from common import AEF, FEATURE_SETS, N_FOLDS, N_REPS, BUDGETS, BLOCK_KM, make_classifier, assign_folds, sample_per_class
from learning_curves_extra import F6, PCS

F6C = F6 + ["lat", "lon", "ai"]
CTX16 = [f"{b}_{s}_r{r}" for b in ("NDVI", "B8", "B11") for s in ("mean", "stdDev") for r in (50, 150)] + \
        ["glcm_contrast", "glcm_ent", "glcm_asm", "glcm_corr"]
S2B = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
F2_L1C = [f"{i}_{s}_L1C" for i in ("NDVI", "MSAVI", "SAVI", "NDMI", "BSI") for s in ("p10", "p50", "p90", "stdDev")]
F3_L1C = [f"{b}_med_L1C" for b in S2B] + F2_L1C
F6_L1C = [f"{b}_q{q}_L1C" for q in range(1, 5) for b in S2B] + F2_L1C + ["VV_median", "VV_stdDev", "VH_median", "VH_stdDev", "elev", "slope"]
COLS = dict(FEATURE_SETS, F6_MULTI=F6, F6_CTX=F6C, F6_TEX=F6 + CTX16, F3_L1C=F3_L1C, F6_L1C=F6_L1C)
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F6_CTX", "F4_AEF", "F4_PCA20"]
CLF = ["lr", "knn"]
OUT = Path("../results/v6"); OUT.mkdir(parents=True, exist_ok=True)
TABLE = "../data/analysis_table_v4.csv"
T_INDEX = {"bare": 0, "lc5": 1, "lc4": 0}          # rng stream index used by the main runs


def load():
    df = pd.read_csv(TABLE)
    for f in ("../data/glance_context_2018.csv", "../data/glance_l1c_2018.csv"):    # 07_context_l1c_extraction.js
        df = df.merge(pd.read_csv(f), on="Glance_ID", how="left", validate="many_to_one")
    ref = df[df["task"].isin(["lc5", "bare"])]       # the table on which the main grid was defined
    lat0 = np.deg2rad(ref["lat"].mean())
    bx = np.floor(df["lon"].to_numpy() * 111.32 * np.cos(lat0) / BLOCK_KM).astype(int)
    by = np.floor(df["lat"].to_numpy() * 110.57 / BLOCK_KM).astype(int)
    df["block"] = [f"b_{a}_{b}" for a, b in zip(bx, by)]
    return df.copy()


def folds_for(df, seed):
    ref = df[df["task"].isin(["lc5", "bare"])]
    f = assign_folds(ref, N_FOLDS, seed)
    mapping = dict(zip(ref["block"], f))
    return df["block"].map(mapping).astype(int)


def fit_predict(pool_tr, pool, test, fs, c, n, seed, rep, pca_cache):
    if fs == "F4_PCA20":
        pp, pt = pca_cache
        Xtr, Xte = pp.loc[pool_tr.index].to_numpy(), pt
    else:
        Xtr, Xte = pool_tr[COLS[fs]].to_numpy(), test[COLS[fs]].to_numpy()
    return make_classifier(c, n, seed + rep).fit(Xtr, pool_tr["class_id"].to_numpy()).predict(Xte)


def cv(seeds, fsets=None, tag="cv"):
    global FS
    if fsets:
        FS = fsets
    df = load()
    for seed in seeds:
        df["fold"] = folds_for(df, seed)
        for task in ["bare", "lc5", "lc4"]:
            if (OUT / f"pred_{tag}_s{seed}_{task}.npz").exists():
                continue
            t0 = time.time(); gt = df[df["task"] == task]
            pos = {ix: i for i, ix in enumerate(gt.index)}
            P = {(fs, c, n): np.full((len(gt), N_REPS), -1, np.int8) for fs in FS for c in CLF for n in BUDGETS}
            for fold in range(N_FOLDS):
                pool, test = gt[gt["fold"] != fold], gt[gt["fold"] == fold]
                rows = np.array([pos[i] for i in test.index])
                pca = PCA(n_components=20, random_state=0).fit(pool[AEF].to_numpy())
                cache = (pd.DataFrame(pca.transform(pool[AEF].to_numpy()), index=pool.index, columns=PCS), pca.transform(test[AEF].to_numpy()))
                for rep in range(N_REPS):
                    rng = np.random.default_rng([seed, T_INDEX[task], fold, rep])
                    for n in BUDGETS:
                        tr = sample_per_class(pool, n, rng)
                        if tr is None:
                            continue
                        for fs in FS:
                            for c in CLF:
                                P[(fs, c, n)][rows, rep] = fit_predict(tr, pool, test, fs, c, n, seed, rep, cache)
            np.savez_compressed(OUT / f"pred_{tag}_s{seed}_{task}.npz", **{f"{fs}|{c}|{n}": v for (fs, c, n), v in P.items()})
            gt[["Glance_ID", "class_id", "site", "sector", "block", "lat", "lon", "fold"]].to_csv(OUT / f"units_cv_s{seed}_{task}.csv", index=False)
            print(f"cv seed {seed} {task} {time.time()-t0:.0f}s", flush=True)


def sector(n=20, seed=7):
    df = load()
    for t_i, (task, gt) in enumerate(sorted(df.groupby("task"), key=lambda x: x[0])):
        P = {}; U = []
        for s_i, sec in enumerate(["west", "centre", "east"]):
            pool, test = gt[gt["sector"] != sec], gt[gt["sector"] == sec]
            pca = PCA(n_components=20, random_state=0).fit(pool[AEF].to_numpy())
            cache = (pd.DataFrame(pca.transform(pool[AEF].to_numpy()), index=pool.index, columns=PCS), pca.transform(test[AEF].to_numpy()))
            for rep in range(N_REPS):
                rng = np.random.default_rng([seed, t_i, s_i, rep])
                for nn in (5, 20):                    # consume the RNG as review_v4.run_sector does
                    tr = sample_per_class(pool, nn, rng)
                    if nn != n or tr is None:
                        continue
                    for fs in FS:
                        for c in CLF:
                            k = (sec, fs, c); P.setdefault(k, np.full((len(test), N_REPS), -1, np.int8))
                            P[k][:, rep] = fit_predict(tr, pool, test, fs, c, n, seed, rep, cache)
            U.append(test[["Glance_ID", "class_id", "site", "sector", "block"]])
        np.savez_compressed(OUT / f"pred_sector_{task}.npz", **{f"{s}|{fs}|{c}": v for (s, fs, c), v in P.items()})
        pd.concat(U).to_csv(OUT / f"units_sector_{task}.csv", index=False)
        print(f"sector {task} done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        cv([int(s) for s in sys.argv[2:]])
    elif sys.argv[1] == "extra":            # GEE baselines added in v6, same draws
        cv([int(s) for s in sys.argv[2:]], ["F3_S2-FULL", "F6_TEX", "F3_L1C", "F6_L1C", "F4_AEF"], "extra")
    else:
        sector()
