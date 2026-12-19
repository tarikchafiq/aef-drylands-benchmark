"""Robustness of the buffered contrasts (LR, 20 labels per class) to the fold x repetition cells left out at
100 km, and a coarser spatial bootstrap for the main contrasts.
(a) cells kept at each buffer distance (of 10 assignments x 5 folds x 20 repetitions);
(b) all distances evaluated on the cells kept at 100 km (same cells for every feature set and distance);
(c) all distances evaluated on complete folds only (folds with all 20 repetitions kept at 100 km);
(d) main contrasts (no buffer), F4 minus the strongest index set (F2 or F3), with 100 km super-blocks
    (4 x 4 blocks of 25 km) as the resampling unit instead of 25 km blocks.
Outputs: results/v7/table_buffer_cells.csv, table_buffer_common_cells.csv, table_superblock_contrasts.csv"""
import numpy as np, pandas as pd
from pathlib import Path
from analyse_v7 import ba_boot_masked
V6, V7 = Path("../results/v6"), Path("../results/v7"); SEEDS = list(range(2026, 2036)); B = 2000; R = 20; A = len(SEEDS)
IDX = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]; FSB = IDX + ["F6_MULTI", "F4_AEF"]
rng = np.random.default_rng(20261223)

def load(task, s, bk, fs, clf="lr", n=20):
    return np.load(V6 / f"pred_cv_s{s}_{task}.npz")[f"{fs}|{clf}|{n}"] if bk == 0 else np.load(V7 / f"pred_buffer{bk}_s{s}_{task}.npz")[fs]

def boots(nunits_inv, nb):
    W = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, nunits_inv]
    M = np.vstack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R
    V = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
    return W, M, V

def contrast(task, U, cls, preds, W, M, V, bases):
    one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, R), np.float32) / R
    pt, dr = {}, {}
    for fs, Ps in preds.items():
        pa, da = [], []
        for a in range(A):
            fold = U[a].fold.to_numpy()
            pa.append(ba_boot_masked(Ps[a], cls, fold, one_w, one_m)[0]); da.append(ba_boot_masked(Ps[a], cls, fold, W, M))
        pt[fs] = np.array(pa); dr[fs] = (np.vstack(da).T * V).sum(1)
    out = []
    for lab, base in bases(pt):
        d = dr["F4_AEF"] - dr[base]
        out.append(dict(contrast=lab, baseline=base, mean_diff=(pt["F4_AEF"] - pt[base]).mean(), ci_low=np.nanpercentile(d, 2.5),
                        ci_high=np.nanpercentile(d, 97.5), p=max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B),
                        assign_pos=int(((pt["F4_AEF"] - pt[base]) > 0).sum())))
    return out

cells, common, sb = [], [], []
for task in ["lc4", "bare", "lc5"]:
    U = [pd.read_csv(V6 / f"units_cv_s{s}_{task}.csv") for s in SEEDS]; cls = U[0].class_id.to_numpy()
    blocks, binv = np.unique(U[0].block, return_inverse=True)
    W, M, V = boots(binv, len(blocks))
    # validity at each distance (identical for every feature set: same draws)
    valid = {}
    for bk in [0, 25, 50, 100]:
        vs = []
        for a, s in enumerate(SEEDS):
            fold = U[a].fold.to_numpy(); per = {}
            for fs in FSB:
                P = load(task, s, bk, fs); per[fs] = np.vstack([(P[fold == f] >= 0).all(axis=0) for f in range(1, 6)])
            assert all((per[fs] == per["F4_AEF"]).all() for fs in FSB)
            vs.append(per["F4_AEF"])
        valid[bk] = np.stack(vs)                                     # A x 5 folds x R
        cells.append(dict(task=task, buffer_km=bk, cells_kept=int(valid[bk].sum()), cells_total=valid[bk].size,
                          folds_complete=int(valid[bk].all(axis=2).sum()), folds_total=A * 5))
    for mode, mask in [("cells kept at 100 km", valid[100]), ("complete folds at 100 km", np.repeat(valid[100].all(axis=2, keepdims=True), R, axis=2))]:
        for bk in [0, 25, 50, 100]:
            preds = {}
            for fs in FSB:
                L = []
                for a, s in enumerate(SEEDS):
                    P = load(task, s, bk, fs).copy(); fold = U[a].fold.to_numpy()
                    for f in range(1, 6):
                        P[np.ix_(fold == f, ~mask[a, f - 1])] = -1
                    L.append(P)
                preds[fs] = L
            res = contrast(task, U, cls, preds, W, M, V, lambda pt: [("F4 - best", max(IDX, key=lambda f: pt[f].mean())), ("F4 - F6", "F6_MULTI")])
            for r in res:
                common.append(dict(task=task, mode=mode, buffer_km=bk, **r))
    # (d) super-blocks of 100 km
    ij = U[0].block.str.extract(r"b_(-?\d+)_(-?\d+)").astype(int)
    sbk = (ij[0] // 4).astype(str) + "_" + (ij[1] // 4).astype(str)
    sblocks, sinv = np.unique(sbk, return_inverse=True)
    Ws, Ms, Vs = boots(sinv, len(sblocks))
    for clf in ["lr", "knn"]:
        for n in [2, 5, 10, 20, 50]:
            preds = {fs: [load(task, s, 0, fs, clf, n) for s in SEEDS] for fs in ["F2_IDX-TS", "F3_S2-FULL", "F4_AEF"]}
            res = contrast(task, U, cls, preds, Ws, Ms, Vs, lambda pt: [("F4 - strongest", max(["F2_IDX-TS", "F3_S2-FULL"], key=lambda f: pt[f].mean()))])
            for r in res:
                sb.append(dict(task=task, clf=clf, n=n, superblocks=len(sblocks), blocks=len(blocks), **r))
    print(task, "done", flush=True)
pd.DataFrame(cells).to_csv(V7 / "table_buffer_cells.csv", index=False)
C = pd.DataFrame(common); C.to_csv(V7 / "table_buffer_common_cells.csv", index=False)
S = pd.DataFrame(sb)
for i, r in S.iterrows():   # Holm across budgets within task x classifier
    pass
S["p_holm"] = S.groupby(["task", "clf"])["p"].transform(lambda p: np.minimum(1, np.maximum.accumulate((p.sort_values() * (len(p) - np.arange(len(p)))).values)[np.argsort(np.argsort(p.values))]))
S.to_csv(V7 / "table_superblock_contrasts.csv", index=False)
print(pd.DataFrame(cells).to_string()); print(C.round(3).to_string()); print(S.round(3).to_string())
