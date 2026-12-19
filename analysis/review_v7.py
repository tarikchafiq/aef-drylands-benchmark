"""v7 analyses (third independent review).

buffer : spatial buffers of 25, 50 and 100 km (training units closer than B km to any test unit removed),
         repeated over the ten fold assignments of review_v6 (seeds 2026-2035), logistic regression, 20 labels
         per class, 20 repetitions, feature sets F1, F2, F3, F6, F4; predictions saved for the refit-based bootstrap.
adapt  : transfer to a held-out aridity zone with k = 0, 2 or 5 labels per class from the target zone added to
         20 labels per class from the two other zones (seed 7, 20 repetitions, logistic regression and k-nearest
         neighbours). Target units used for training are excluded from evaluation (prediction -1).
Output : results/v7/pred_buffer{B}_s<seed>_<task>.npz, pred_adapt_<task>.npz, units_adapt_<task>.csv
"""
import sys, time
import numpy as np, pandas as pd
from pathlib import Path
from common import N_FOLDS, N_REPS, make_classifier, sample_per_class
from review_v6 import load, folds_for, COLS, T_INDEX
from review_v4 import haversine_km

OUT = Path("../results/v7"); OUT.mkdir(parents=True, exist_ok=True)
FSB = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"]
SEEDS = list(range(2026, 2036))


def buffer(seeds, buffers=(25.0, 50.0, 100.0), n=20):
    df = load()
    for seed in seeds:
        df["fold"] = folds_for(df, seed)
        for task in ["bare", "lc5", "lc4"]:
            gt = df[df["task"] == task]; pos = {ix: i for i, ix in enumerate(gt.index)}
            for B in buffers:
                f = OUT / f"pred_buffer{int(B)}_s{seed}_{task}.npz"
                if f.exists():
                    continue
                t0 = time.time(); P = {fs: np.full((len(gt), N_REPS), -1, np.int8) for fs in FSB}
                for fold in range(N_FOLDS):
                    pool, test = gt[gt["fold"] != fold], gt[gt["fold"] == fold]
                    d = haversine_km(pool["lat"].to_numpy(), pool["lon"].to_numpy(), test["lat"].to_numpy(), test["lon"].to_numpy()).min(axis=1)
                    pool = pool[d >= B]; rows = np.array([pos[i] for i in test.index])
                    for rep in range(N_REPS):
                        rng = np.random.default_rng([seed, T_INDEX[task], fold, rep, int(B)])
                        tr = sample_per_class(pool, n, rng)
                        if tr is None:
                            continue
                        for fs in FSB:
                            P[fs][rows, rep] = make_classifier("lr", n, seed + rep).fit(tr[COLS[fs]].to_numpy(), tr["class_id"].to_numpy()).predict(test[COLS[fs]].to_numpy())
                np.savez_compressed(f, **P)
                print(f"buffer {B:.0f} seed {seed} {task} {time.time()-t0:.0f}s", flush=True)


def adapt(n=20, ks=(0, 2, 5), seed=7, tag="adapt"):
    df = load()
    for t_i, task in enumerate(["bare", "lc4", "lc5"]):
        gt = df[df["task"] == task]; P, U = {}, []
        for z_i, zone in enumerate(sorted(gt["site"].unique())):
            pool, target = gt[gt["site"] != zone], gt[gt["site"] == zone]
            U.append(target[["Glance_ID", "class_id", "site", "block"]])
            for rep in range(N_REPS):
                rng = np.random.default_rng([seed, t_i, z_i, rep])
                tr0 = sample_per_class(pool, n, rng)
                if tr0 is None:
                    continue
                order = {c: g.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).index for c, g in target.groupby("class_id")}
                for k in ks:
                    add = [ix for c, ixs in order.items() if len(ixs) > k for ix in ixs[:k]]   # nested: the 2 are among the 5
                    tr = pd.concat([tr0, target.loc[add]]); mask = ~target.index.isin(add)
                    for fs in FSB:
                        for c in ["lr", "knn"]:
                            key = (zone, k, fs, c); P.setdefault(key, np.full((len(target), N_REPS), -1, np.int8))
                            pred = make_classifier(c, n, seed + rep).fit(tr[COLS[fs]].to_numpy(), tr["class_id"].to_numpy()).predict(target[COLS[fs]].to_numpy())
                            P[key][mask, rep] = pred[mask]
            print(f"adapt {task} {zone} done", flush=True)
        np.savez_compressed(OUT / f"pred_{tag}_{task}.npz", **{f"{z}|{k}|{fs}|{c}": v for (z, k, fs, c), v in P.items()})
        pd.concat(U).to_csv(OUT / f"units_{tag}_{task}.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "buffer":
        buffer([int(s) for s in sys.argv[2:]] or SEEDS)
    elif sys.argv[1] == "transfer_seeds":   # zone transfer without target labels, one extra seed per call
        for sd in [int(x) for x in sys.argv[2:]]:
            adapt(ks=(0,), seed=sd, tag=f"transfer_s{sd}")
    else:
        adapt()
