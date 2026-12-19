"""Inference for review_v7.py.

buffer : F4 minus the best index set (F1-F3, chosen on means) and F4 minus F6 at 20 labels per class (LR),
         for 0 (from review_v6 seed files), 25, 50 and 100 km buffers; refit-based two-level bootstrap over
         blocks, assignments and repetitions (2,000 replicates).
adapt  : transfer to each held-out aridity zone with k = 0, 2, 5 target labels per class; gain of F4 over the
         best index set (chosen on means at each k), bootstrap over the zone's blocks and repetitions.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from analyse_v6 import ba_boot


def ba_boot_masked(P, cls, fold, W, M):
    """As analyse_v6.ba_boot, but fold x repetition cells without predictions (-1: the buffered pool lacked
    enough units of a class) are left out instead of being counted as errors."""
    C = (P == cls[:, None]).astype(np.float32); out = []
    for f in np.unique(fold):
        vr = (P[fold == f] >= 0).all(axis=0).astype(np.float32)          # reps with predictions in this fold
        if vr.sum() == 0:
            continue
        Mv = M * vr; rec = []
        for k in np.unique(cls[fold == f]):
            ix = np.where((fold == f) & (cls == k))[0]
            num = ((W[:, ix] @ C[ix]) * Mv).sum(1); den = W[:, ix].sum(1) * Mv.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rec.append(num / den)
        out.append(np.nanmean(np.vstack(rec), axis=0))
    return np.nanmean(np.vstack(out), axis=0)

V6, V7 = Path("../results/v6"), Path("../results/v7"); SEEDS = list(range(2026, 2036)); B = 2000
IDX = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]; FSB = IDX + ["F6_MULTI", "F4_AEF"]


def part_buffer():
    rng = np.random.default_rng(20261220); rows = []
    for task in ["lc4", "bare", "lc5"]:
        U = [pd.read_csv(V6 / f"units_cv_s{s}_{task}.csv") for s in SEEDS]
        cls = U[0].class_id.to_numpy(); blocks, binv = np.unique(U[0].block, return_inverse=True); nb = len(blocks); A = len(SEEDS); R = 20
        Wb = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
        Mr = np.vstack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R
        Va = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
        one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, R), np.float32) / R
        for bk in [0, 25, 50, 100]:
            pt, dr = {}, {}
            for fs in FSB:
                pa, da = [], []
                for a, s in enumerate(SEEDS):
                    P = np.load(V6 / f"pred_cv_s{s}_{task}.npz")[f"{fs}|lr|20"] if bk == 0 else np.load(V7 / f"pred_buffer{bk}_s{s}_{task}.npz")[fs]
                    fold = U[a].fold.to_numpy()
                    pa.append(ba_boot_masked(P, cls, fold, one_w, one_m)[0]); da.append(ba_boot_masked(P, cls, fold, Wb, Mr))
                pt[fs] = np.array(pa); dr[fs] = (np.vstack(da).T * Va).sum(1)
            best = max(IDX, key=lambda f: pt[f].mean())
            for lab, base in [("F4 - best", best), ("F4 - F6", "F6_MULTI")]:
                d = dr["F4_AEF"] - dr[base]; m = (pt["F4_AEF"] - pt[base]).mean()
                p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                rows.append(dict(task=task, buffer_km=bk, contrast=lab, baseline=base, mean_diff=m, ci_low=np.nanpercentile(d, 2.5),
                                 ci_high=np.nanpercentile(d, 97.5), p=p, f4=pt["F4_AEF"].mean()))
        print("buffer", task, "done", flush=True)
    pd.DataFrame(rows).to_csv(V7 / "table_buffer_refit.csv", index=False)


def part_adapt():
    rng = np.random.default_rng(20261221); rows = []
    for task in ["lc4", "bare", "lc5"]:
        u = pd.read_csv(V7 / f"units_adapt_{task}.csv"); P = np.load(V7 / f"pred_adapt_{task}.npz")
        for zone in sorted(u.site.unique()):
            zt = u[u.site == zone].reset_index(drop=True); cls = zt.class_id.to_numpy()
            bl, binv = np.unique(zt.block, return_inverse=True); nb = len(bl); R = 20
            W = np.vstack([np.ones(nb)] + [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
            M = np.vstack([np.ones(R)] + [np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32)
            for c in ["lr", "knn"]:
                for k in [0, 2, 5]:
                    v = {}
                    for fs in FSB:
                        pr = P[f"{zone}|{k}|{fs}|{c}"]; valid = (pr >= 0).astype(np.float32); corr = ((pr == cls[:, None]) & (pr >= 0)).astype(np.float32)
                        rec = []
                        for kk in np.unique(cls):
                            ix = cls == kk
                            num = (W[:, ix] @ corr[ix]) * M; den = (W[:, ix] @ valid[ix]) * M
                            with np.errstate(invalid="ignore", divide="ignore"):
                                rec.append(num.sum(1) / den.sum(1))
                        v[fs] = np.nanmean(np.vstack(rec), axis=0)
                    best = max(IDX, key=lambda f: v[f][0])
                    for base, lab in [(best, "F4 - best"), ("F6_MULTI", "F4 - F6")]:
                        d = v["F4_AEF"][1:] - v[base][1:]
                        rows.append(dict(task=task, zone=zone, clf=c, k=k, contrast=lab, baseline=base, f4=v["F4_AEF"][0], base_ba=v[base][0],
                                         gain=v["F4_AEF"][0] - v[base][0], ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5)))
        print("adapt", task, "done", flush=True)
    pd.DataFrame(rows).to_csv(V7 / "table_adapt.csv", index=False)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        {"buffer": part_buffer, "adapt": part_adapt}[part]()
