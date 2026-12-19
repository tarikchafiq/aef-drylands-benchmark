"""Pre-registered confirmatory replication (osf.io/m4r5y): southern Africa, 2018.
Implements protocol_preregistered.md exactly: tasks lc5, lc4 (primary) and bare (secondary); feature sets
F1, F2, F3, F4, F6 and, as secondary controls, F3-L1C and F6-L1C; budgets 2, 5, 10, 20, 50 labels per
class (a budget is kept only if every training fold of the first assignment holds that many units of every
class); 20 repetitions; 25 km blocks, five folds, ten assignments (seeds 2026-2035); logistic regression and
k-nearest neighbours with the settings of the main study. Units with a missing feature value are dropped
and counted. Writes predictions to results/confirm/.
Usage: python confirm_run.py <seed> [<seed> ...]"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from common import AEF, FEATURE_SETS, N_FOLDS, N_REPS, BUDGETS, BLOCK_KM, make_classifier, assign_folds, sample_per_class
from learning_curves_extra import F6
from review_v6 import F3_L1C, F6_L1C

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "confirm"; OUT.mkdir(parents=True, exist_ok=True)
COLS = dict(FEATURE_SETS, F6_MULTI=F6, F3_L1C=F3_L1C, F6_L1C=F6_L1C)
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F4_AEF", "F6_MULTI", "F3_L1C", "F6_L1C"]
CLF = ["lr", "knn"]
T_INDEX = {"bare": 0, "lc5": 1, "lc4": 0}
MAP5 = {4: 0, 7: 1, 6: 2, 5: 3, 3: 4}        # barren, herbaceous, shrub, trees, built-up (main study coding)


def build():
    raw = pd.read_csv(ROOT / "data" / "confirm_southern_africa_2018.csv")
    need = sorted({c for fs in FS for c in COLS[fs]})
    ok = raw[need].notna().all(axis=1)
    info = {"units_extracted": int(len(raw)), "units_dropped_missing": int((~ok).sum())}
    d = raw[ok].copy()
    lat0 = np.deg2rad(d["lat"].mean())
    bx = np.floor(d["lon"].to_numpy() * 111.32 * np.cos(lat0) / BLOCK_KM).astype(int)
    by = np.floor(d["lat"].to_numpy() * 110.57 / BLOCK_KM).astype(int)
    d["block"] = [f"b_{a}_{b}" for a, b in zip(bx, by)]
    d["site"] = np.where(d.ai < 0.03, "hyperarid", np.where(d.ai < 0.2, "arid", "semiarid_dry_subhumid"))
    t5 = d.assign(task="lc5", class_id=d.L1.map(MAP5))
    t4 = d[d.L1 != 3].assign(task="lc4", class_id=lambda x: x.L1.map(MAP5))
    tb = d[d.L1 != 3].assign(task="bare", class_id=lambda x: (x.L1 == 4).astype(int))
    return pd.concat([t5, t4, tb], ignore_index=True), info


def folds_for(df, seed):
    ref = df[df.task == "lc5"]
    f = assign_folds(ref, N_FOLDS, seed)
    return df["block"].map(dict(zip(ref["block"], f))).astype(int)


def budgets_ok(df):
    """Budget rule of the protocol, on the first assignment (seed 2026)."""
    df = df.copy(); df["fold"] = folds_for(df, 2026); out = {}
    for task, g in df.groupby("task"):
        mins = min(g[g.fold != f].groupby("class_id").size().min() for f in range(N_FOLDS))
        out[task] = [n for n in BUDGETS if n <= mins]
    return out


def run(seeds):
    df, info = build(); keep = budgets_ok(df)
    json.dump({**info, "budgets_kept": keep, "units_by_task": df.groupby("task").size().to_dict()},
              open(OUT / "design.json", "w"), indent=1)
    for seed in seeds:
        df["fold"] = folds_for(df, seed)
        for task in ["lc5", "lc4", "bare"]:
            if (OUT / f"pred_s{seed}_{task}.npz").exists():
                continue
            t0 = time.time(); gt = df[df.task == task].reset_index(drop=True)
            P = {(fs, c, n): np.full((len(gt), N_REPS), -1, np.int8) for fs in FS for c in CLF for n in keep[task]}
            for fold in range(N_FOLDS):
                pool, test = gt[gt.fold != fold], gt[gt.fold == fold]
                rows = test.index.to_numpy()
                for rep in range(N_REPS):
                    rng = np.random.default_rng([seed, T_INDEX[task], fold, rep])
                    for n in BUDGETS:                      # draws consumed for every budget, as in the main study
                        tr = sample_per_class(pool, n, rng)
                        if tr is None or n not in keep[task]:
                            continue
                        for fs in FS:
                            Xtr, Xte = tr[COLS[fs]].to_numpy(), test[COLS[fs]].to_numpy()
                            for c in CLF:
                                P[(fs, c, n)][rows, rep] = make_classifier(c, n, seed + rep).fit(Xtr, tr.class_id.to_numpy()).predict(Xte)
            np.savez_compressed(OUT / f"pred_s{seed}_{task}.npz", **{f"{fs}|{c}|{n}": v for (fs, c, n), v in P.items()})
            gt[["Glance_ID", "class_id", "site", "block", "lat", "lon", "fold", "country"]].to_csv(OUT / f"units_s{seed}_{task}.csv", index=False)
            print(f"seed {seed} {task} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    run([int(s) for s in sys.argv[1:]])
