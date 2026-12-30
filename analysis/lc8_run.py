"""Exploratory eight-class task (not part of the pre-registered protocol osf.io/m4r5y).
Classes from GLanCE Level 2 (2018 units already used in the study): soil, rock, beach/sand, trees
(deciduous + evergreen + mixed), shrub, grassland, agriculture, developed. Same design as the main runs:
25 km blocks, five folds, ten assignments (seeds 2026-2035), budgets 2-50 labels per class (kept only if every
training fold of the first assignment holds that many units of every class), 20 repetitions, logistic
regression and k-nearest neighbours, paired draws across feature sets.
Regions: 'north' (North Africa and the Sahel, main study) and 'south' (southern African replication units).
Usage: python lc8_run.py north|south <seed> [<seed> ...]"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURE_SETS, N_FOLDS, N_REPS, BUDGETS, BLOCK_KM, make_classifier, assign_folds, sample_per_class
from learning_curves_extra import F6

ROOT = Path(__file__).resolve().parents[1]
COLS = dict(FEATURE_SETS, F6_MULTI=F6)
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F4_AEF", "F6_MULTI"]
CLF = ["lr", "knn"]
MAP8 = {4: 0, 5: 1, 6: 2, 7: 3, 8: 3, 9: 3, 10: 4, 11: 5, 12: 6, 3: 7}
NAMES8 = ["soil", "rock", "sand", "trees", "shrub", "grassland", "agriculture", "developed"]


def build(region):
    if region == "north":
        raw = pd.read_csv(ROOT / "data" / "analysis_table_v4.csv")
        ref = raw[raw["task"].isin(["lc5", "bare"])]
        lat0 = np.deg2rad(ref["lat"].mean())                      # same grid as the main runs
        raw = raw[raw.task == "lc5"].copy()
    else:
        raw = pd.read_csv(ROOT / "data" / "confirm_southern_africa_2018.csv")
        lat0 = np.deg2rad(raw["lat"].mean())
        raw["site"] = np.where(raw.ai < 0.03, "hyperarid", np.where(raw.ai < 0.2, "arid", "semiarid_dry_subhumid"))
    need = sorted({c for fs in FS for c in COLS[fs]})
    ok = raw[need].notna().all(axis=1) & raw.L2.isin(MAP8.keys())
    d = raw[ok].copy().reset_index(drop=True)
    d["class_id"] = d.L2.map(MAP8).astype(int)
    bx = np.floor(d["lon"].to_numpy() * 111.32 * np.cos(lat0) / BLOCK_KM).astype(int)
    by = np.floor(d["lat"].to_numpy() * 110.57 / BLOCK_KM).astype(int)
    d["block"] = [f"b_{a}_{b}" for a, b in zip(bx, by)]
    return d, {"units": int(len(d)), "dropped": int((~ok).sum()),
               "class_counts": {NAMES8[k]: int(v) for k, v in d.class_id.value_counts().sort_index().items()}}


def run(region, seeds):
    out = ROOT / "results" / "lc8" / region; out.mkdir(parents=True, exist_ok=True)
    d, info = build(region)
    d["fold"] = assign_folds(d, N_FOLDS, 2026)
    mins = min(d[d.fold != f].groupby("class_id").size().min() for f in range(N_FOLDS))
    keep = [n for n in BUDGETS if n <= mins]
    json.dump({**info, "budgets_kept": keep}, open(out / "design.json", "w"), indent=1)
    for seed in seeds:
        if (out / f"pred_s{seed}.npz").exists():
            continue
        t0 = time.time()
        d["fold"] = assign_folds(d, N_FOLDS, seed)
        P = {(fs, c, n): np.full((len(d), N_REPS), -1, np.int8) for fs in FS for c in CLF for n in keep}
        for fold in range(N_FOLDS):
            pool, test = d[d.fold != fold], d[d.fold == fold]
            rows = test.index.to_numpy()
            for rep in range(N_REPS):
                rng = np.random.default_rng([seed, 8, fold, rep])
                for n in BUDGETS:
                    tr = sample_per_class(pool, n, rng)
                    if tr is None or n not in keep:
                        continue
                    for fs in FS:
                        Xtr, Xte = tr[COLS[fs]].to_numpy(), test[COLS[fs]].to_numpy()
                        for c in CLF:
                            P[(fs, c, n)][rows, rep] = make_classifier(c, n, seed + rep).fit(Xtr, tr.class_id.to_numpy()).predict(Xte)
        np.savez_compressed(out / f"pred_s{seed}.npz", **{f"{fs}|{c}|{n}": v for (fs, c, n), v in P.items()})
        d[["Glance_ID", "class_id", "site", "block", "lat", "lon", "fold", "ai"]].to_csv(out / f"units_s{seed}.csv", index=False)
        print(f"{region} seed {seed} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], [int(s) for s in sys.argv[2:]])
