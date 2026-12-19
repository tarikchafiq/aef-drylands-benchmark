"""Hierarchical spatial-block bootstrap on saved predictions (manuscript v5, Section 3.6).

Inputs (written by review_v5.py): results/v5/pred_cv_<task>.npz, units_cv_<task>.csv,
pred_transfer_<task>.npz, units_transfer_<task>.csv; results/v4/table_contrasts_v4.csv
(units positive and the random-forest corrected t-test).
Outputs: results/v5/boot_cv_<task>.npz, table_pooled_means_v5.csv, table_contrasts_boot.csv,
table_transfer_boot_n20.csv, T6.md, T7.md, S9.md.
Each replicate resamples 25 km blocks with replacement (unit weight = times its block is drawn)
and the 20 repetitions with replacement; models are not refitted.
"""
import numpy as np, pandas as pd

V5 = "../results/v5"; V4 = "../results/v4"
B = 2000
NB = [2, 5, 10, 20, 50]; CLF = ["lr", "knn"]


def ba_matrix(correct, cls, fold, w, K, folds):
    out = np.empty((len(folds), correct.shape[1]))
    for fi, f in enumerate(folds):
        m = fold == f; c = correct[m]; ww = w[m]; cl = cls[m]
        rec = [(ww[cl == k][:, None] * c[cl == k]).sum(0) / ww[cl == k].sum() for k in range(K) if ww[cl == k].sum() > 0]
        out[fi] = np.mean(rec, axis=0)
    return out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj


# 1. cross-validation bootstrap
rng = np.random.default_rng(20261217); point = []
for task in ["lc4", "bare", "lc5"]:
    u = pd.read_csv(f"{V5}/units_cv_{task}.csv"); P = np.load(f"{V5}/pred_cv_{task}.npz")
    cls = u.class_id.to_numpy(); fold = u.fold.to_numpy(); K = cls.max() + 1; folds = np.sort(u.fold.unique())
    blocks, binv = np.unique(u.block.to_numpy(), return_inverse=True); nb = len(blocks)
    R = P["F4_AEF|lr|2"].shape[1]
    C = {k: (P[k] == cls[:, None]) for k in P.files}
    w1 = np.ones(len(u)); BA0 = {k: ba_matrix(C[k], cls, fold, w1, K, folds) for k in C}
    draws = {k: np.empty(B) for k in C}
    for b in range(B):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)[binv]; reps = rng.integers(0, R, R)
        for k in C:
            draws[k][b] = ba_matrix(C[k][:, reps], cls, fold, w, K, folds).mean()
    for k in C:
        fs, c, n = k.split("|"); point.append(dict(task=task, featureset=fs, clf=c, n=int(n), bal_acc=BA0[k].mean()))
    np.savez_compressed(f"{V5}/boot_cv_{task}.npz", **draws)
pt = pd.DataFrame(point); pt.to_csv(f"{V5}/table_pooled_means_v5.csv", index=False)

# 2. contrasts
P0 = pt.set_index(["task", "clf", "n", "featureset"]).bal_acc; rows = []
PAIRS = {"F4 - F6": ("F4_AEF", "F6_MULTI"), "F4 - F6_CTX": ("F4_AEF", "F6_CTX"), "PCA20 - F3": ("F4_PCA20", "F3_S2-FULL"),
         "F6 - F3": ("F6_MULTI", "F3_S2-FULL"), "F6_CTX - F6": ("F6_CTX", "F6_MULTI")}
for task in ["lc4", "bare", "lc5"]:
    D = np.load(f"{V5}/boot_cv_{task}.npz")
    for c in CLF:
        for label in ["F4 - strongest", "F4 - best"] + list(PAIRS):
            tmp = []
            for n in NB:
                g = P0.loc[(task, c, n)]
                if label == "F4 - strongest":
                    a, b = "F4_AEF", ("F2_IDX-TS" if g["F2_IDX-TS"] >= g["F3_S2-FULL"] else "F3_S2-FULL")
                elif label == "F4 - best":
                    a, b = "F4_AEF", g[["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]].idxmax()
                else:
                    a, b = PAIRS[label]
                d = D[f"{a}|{c}|{n}"] - D[f"{b}|{c}|{n}"]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                tmp.append(dict(task=task, clf=c, contrast=label, n=n, baseline=b, mean_diff=g[a] - g[b], ci_low=lo, ci_high=hi, p=p))
            for t, q in zip(tmp, holm([t["p"] for t in tmp])):
                t["p_holm"] = q; rows.append(t)
K = pd.DataFrame(rows); K.to_csv(f"{V5}/table_contrasts_boot.csv", index=False)

# 3. transfer across aridity zones, n = 20: bootstrap within the held-out zone
rng = np.random.default_rng(7); trows = []
for task in ["lc4", "bare", "lc5"]:
    u = pd.read_csv(f"{V5}/units_transfer_{task}.csv"); P = np.load(f"{V5}/pred_transfer_{task}.npz")
    for tg in sorted({k.split("|")[0] for k in P.files}):
        keys = [k for k in P.files if k.startswith(tg + "|")]
        sub = u[u.site == tg].reset_index(drop=True); cls = sub.class_id.to_numpy(); Kc = cls.max() + 1
        blocks, binv = np.unique(sub.block.to_numpy(), return_inverse=True); nb = len(blocks)
        C = {k.split("|", 1)[1]: (P[k] == cls[:, None]) for k in keys}; R = next(iter(C.values())).shape[1]

        def ba(c, w):
            return np.mean([(w[cls == k][:, None] * c[cls == k]).sum(0) / w[cls == k].sum() for k in range(Kc) if w[cls == k].sum() > 0], axis=0).mean()
        pt0 = {k: ba(c, np.ones(len(sub))) for k, c in C.items()}; dr = {k: np.empty(B) for k in C}
        for b in range(B):
            w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)[binv]; reps = rng.integers(0, R, R)
            for k, c in C.items():
                dr[k][b] = ba(c[:, reps], w)
        for clf in CLF:
            idx = {f: pt0[f"{f}|{clf}"] for f in ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]}; best = max(idx, key=idx.get)
            for a in ["F4_AEF", "F6_MULTI", "F6_CTX"]:
                if f"{a}|{clf}" not in pt0:
                    continue
                d = dr[f"{a}|{clf}"] - dr[f"{best}|{clf}"]
                trows.append(dict(task=task, target=tg, clf=clf, fs=a, best=best, best_ba=idx[best], ba=pt0[f"{a}|{clf}"],
                                  diff=pt0[f"{a}|{clf}"] - idx[best], ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                                  n_units=len(sub), n_blocks=nb, class_counts=";".join(str((cls == k).sum()) for k in range(Kc))))
pd.DataFrame(trows).to_csv(f"{V5}/table_transfer_boot_n20.csv", index=False)
print("done; markdown tables T6, T7, S9 are written by make_tables_v5.py")
