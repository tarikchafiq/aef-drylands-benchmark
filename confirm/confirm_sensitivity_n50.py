"""Sensitivity (not pre-registered): at 50 labels per class in the five-class task, folds whose training pool
holds fewer than 50 built-up units in 4 of the 10 assignments get no prediction. The pre-registered analysis
scores those cells as errors for every feature set; this script drops them instead (same cells for every
feature set), with the same refit-based bootstrap. Output: results/confirm/table_confirm_n50_masked.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyse_v7 import ba_boot_masked
R = Path(__file__).resolve().parents[1] / "results" / "confirm"; SEEDS = list(range(2026, 2036)); B = 2000; A = 10; RR = 20
FS = ["F2_IDX-TS", "F3_S2-FULL", "F4_AEF", "F6_MULTI", "F6_L1C"]
rng = np.random.default_rng(20261219); rows = []
for task in ["lc5"]:
    U = [pd.read_csv(R / f"units_s{s}_{task}.csv") for s in SEEDS]; cls = U[0].class_id.to_numpy()
    bl, binv = np.unique(U[0].block, return_inverse=True); nb = len(bl)
    W = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
    M = np.vstack([np.bincount(rng.integers(0, RR, RR), minlength=RR) for _ in range(B)]).astype(np.float32) / RR
    V = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
    ow = np.ones((1, len(cls)), np.float32); om = np.ones((1, RR), np.float32) / RR
    for c in ["lr", "knn"]:
        pt, dr = {}, {}
        for fs in FS:
            pa, da = [], []
            for a, s in enumerate(SEEDS):
                P = np.load(R / f"pred_s{s}_{task}.npz")[f"{fs}|{c}|50"]; fold = U[a].fold.to_numpy()
                pa.append(ba_boot_masked(P, cls, fold, ow, om)[0]); da.append(ba_boot_masked(P, cls, fold, W, M))
            pt[fs] = np.array(pa); dr[fs] = (np.vstack(da).T * V).sum(1)
        best = "F2_IDX-TS" if pt["F2_IDX-TS"].mean() >= pt["F3_S2-FULL"].mean() else "F3_S2-FULL"
        for lab, base in [("F4 - strongest", best), ("F4 - F6", "F6_MULTI"), ("F4 - F6_L1C", "F6_L1C")]:
            d = dr["F4_AEF"] - dr[base]
            rows.append(dict(task=task, clf=c, n=50, contrast=lab, baseline=base, ba_f4=pt["F4_AEF"].mean(), ba_base=pt[base].mean(),
                             mean_diff=(pt["F4_AEF"] - pt[base]).mean(), ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5)))
T = pd.DataFrame(rows); T.to_csv(R / "table_confirm_n50_masked.csv", index=False); print(T.round(3).to_string())
