"""Inference for the v6 analyses (run after review_v6.py).

A. Refit-based inference over 10 block-to-fold assignments (seeds 2026-2035), logistic regression and
   k-nearest neighbours. Point estimate: whole-fold balanced accuracy averaged over folds, repetitions and
   assignments. Uncertainty: two-level bootstrap (2,000 replicates) that resamples 25 km blocks (unit weights),
   assignments and repetitions with replacement; because every assignment refits every model on new training
   draws, the interval includes the variability of refitting. Holm adjustment across budgets.
B. Four-class task on the shared fold assignment (seed 2026) against the v5 main run.
C. Transfer: held-out longitude sectors (block bootstrap within the sector), and a composition-matched
   comparison on identical units: for each aridity zone, the gain of F4 over an index set when (i) the zone
   is in training (cross-validation, seed 2026), (ii) the unit's longitude sector is held out, (iii) the whole
   zone is held out. All three are evaluated on the units of that zone, with the same classes.
Outputs in results/v6.
"""
import numpy as np, pandas as pd
from pathlib import Path

V6, V5 = Path("../results/v6"), Path("../results/v5")
SEEDS = list(range(2026, 2036)); B = 2000; NB = [2, 5, 10, 20, 50]; CLF = ["lr", "knn"]
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F6_CTX", "F4_AEF", "F4_PCA20"]
IDX = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj


def ba_boot(C, cls, fold, W, M):
    """Whole-fold balanced accuracy averaged over folds; C units x reps (bool), W B x units (weights),
    M B x reps (repetition multiplicities / R). Returns B values (W, M = ones gives the point estimate)."""
    out = []
    for f in np.unique(fold):
        rec = []
        for k in np.unique(cls[fold == f]):
            ix = np.where((fold == f) & (cls == k))[0]
            den = W[:, ix].sum(1)
            num = (W[:, ix] @ C[ix].astype(np.float32)) * M        # B x R
            with np.errstate(invalid="ignore", divide="ignore"):
                rec.append(num.sum(1) / den)
        out.append(np.nanmean(np.vstack(rec), axis=0))
    return np.mean(np.vstack(out), axis=0)


def part_a():
    rng = np.random.default_rng(20261218); rows, per_assign = [], []
    for task in ["lc4", "bare", "lc5"]:
        U = [pd.read_csv(V6 / f"units_cv_s{s}_{task}.csv") for s in SEEDS]
        assert all((u.Glance_ID == U[0].Glance_ID).all() for u in U)
        cls = U[0].class_id.to_numpy(); blocks, binv = np.unique(U[0].block, return_inverse=True); nb = len(blocks)
        P = [np.load(V6 / f"pred_cv_s{s}_{task}.npz") for s in SEEDS]
        R = P[0]["F4_AEF|lr|2"].shape[1]; A = len(SEEDS)
        Wb = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
        Mr = np.vstack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R
        Va = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
        one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, R), np.float32) / R
        point, draws = {}, {}
        for c in CLF:
            for n in NB:
                for fs in FS:
                    key = f"{fs}|{c}|{n}"; pa, da = [], []
                    for a in range(A):
                        Ck = P[a][key] == cls[:, None]; fold = U[a].fold.to_numpy()
                        pa.append(ba_boot(Ck, cls, fold, one_w, one_m)[0]); da.append(ba_boot(Ck, cls, fold, Wb, Mr))
                    point[key] = np.array(pa); draws[key] = (np.vstack(da).T * Va).sum(1)
                    for a in range(A):
                        per_assign.append(dict(task=task, clf=c, n=n, featureset=fs, seed=SEEDS[a], bal_acc=pa[a]))
            print(task, c, "done", flush=True)
        for c in CLF:
            for lab in ["F4 - strongest", "F4 - F6", "F4 - F6_CTX", "PCA20 - F3", "F6 - F3"]:
                tmp = []
                for n in NB:
                    m = {fs: point[f"{fs}|{c}|{n}"].mean() for fs in FS}
                    a_, b_ = {"F4 - strongest": ("F4_AEF", "F2_IDX-TS" if m["F2_IDX-TS"] >= m["F3_S2-FULL"] else "F3_S2-FULL"),
                              "F4 - F6": ("F4_AEF", "F6_MULTI"), "F4 - F6_CTX": ("F4_AEF", "F6_CTX"),
                              "PCA20 - F3": ("F4_PCA20", "F3_S2-FULL"), "F6 - F3": ("F6_MULTI", "F3_S2-FULL")}[lab]
                    pa = point[f"{a_}|{c}|{n}"] - point[f"{b_}|{c}|{n}"]; d = draws[f"{a_}|{c}|{n}"] - draws[f"{b_}|{c}|{n}"]
                    p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                    tmp.append(dict(task=task, clf=c, contrast=lab, n=n, baseline=b_, mean_diff=pa.mean(), sd_assign=pa.std(ddof=1),
                                    assign_pos=int((pa > 0).sum()), ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), p=p))
                for t, q in zip(tmp, holm([t["p"] for t in tmp])):
                    t["p_holm"] = q; rows.append(t)
    pd.DataFrame(rows).to_csv(V6 / "table_contrasts_refit.csv", index=False)
    pd.DataFrame(per_assign).to_csv(V6 / "table_ba_per_assignment.csv", index=False)


def part_b():
    pa = pd.read_csv(V6 / "table_ba_per_assignment.csv"); old = pd.read_csv(V5 / "table_pooled_means_v5.csv")
    new = pa[(pa.task == "lc4") & (pa.seed == 2026)].rename(columns={"bal_acc": "shared"})
    j = new.merge(old[old.task == "lc4"], on=["task", "clf", "n", "featureset"])
    j["delta"] = j.shared - j.bal_acc
    j.to_csv(V6 / "table_lc4_shared_vs_v5.csv", index=False)
    rows = []
    for (c, n), g in j.groupby(["clf", "n"]):
        g = g.set_index("featureset")
        for col in ["shared", "bal_acc"]:
            s = "F2_IDX-TS" if g.loc["F2_IDX-TS", col] >= g.loc["F3_S2-FULL", col] else "F3_S2-FULL"
            rows.append(dict(clf=c, n=n, version=col, f4_minus_strongest=g.loc["F4_AEF", col] - g.loc[s, col]))
    pd.DataFrame(rows).pivot_table(index=["clf", "n"], columns="version", values="f4_minus_strongest").to_csv(V6 / "table_lc4_shared_contrast.csv")


def recall_ba(C, cls, w, M):
    rec = []
    for k in np.unique(cls):
        ix = cls == k; den = w[:, ix].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec.append(((w[:, ix] @ C[ix].astype(np.float32)) * M).sum(1) / den)
    return np.nanmean(np.vstack(rec), axis=0)


def part_c():
    rng = np.random.default_rng(71); srows, mrows = [], []
    for task in ["lc4", "bare", "lc5"]:
        us = pd.read_csv(V6 / f"units_sector_{task}.csv"); ps = np.load(V6 / f"pred_sector_{task}.npz")
        ut = pd.read_csv(V5 / f"units_transfer_{task}.csv"); pt = np.load(V5 / f"pred_transfer_{task}.npz")
        ucv = pd.read_csv(V6 / f"units_cv_s2026_{task}.csv"); pcv = np.load(V6 / f"pred_cv_s2026_{task}.npz")
        R = 20
        # sector held out, all units of the sector
        for sec in ["west", "centre", "east"]:
            m = (us.sector == sec).to_numpy(); sub = us[m]; cls = sub.class_id.to_numpy()
            bl, binv = np.unique(sub.block, return_inverse=True); nb = len(bl)
            W = np.vstack([np.ones(nb)] + [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
            M = np.vstack([np.ones(R)] + [np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R
            off = int(np.flatnonzero(m)[0])
            for c in CLF:
                v = {fs: recall_ba(ps[f"{sec}|{fs}|{c}"] == cls[:, None], cls, W, M) for fs in FS}
                best = max(IDX, key=lambda f: v[f][0])
                for fs in ["F4_AEF", "F6_MULTI"]:
                    d = v[fs][1:] - v[best][1:]
                    srows.append(dict(task=task, sector=sec, clf=c, fs=fs, best=best, best_ba=v[best][0], ba=v[fs][0], diff=v[fs][0] - v[best][0],
                                      ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), n_units=len(sub),
                                      class_counts=";".join(str((cls == k).sum()) for k in range(cls.max() + 1))))
        # composition-matched comparison on the units of each zone
        for zone in sorted(ut.site.unique()):
            zt = ut[ut.site == zone].reset_index(drop=True); cls = zt.class_id.to_numpy(); ids = zt.Glance_ID.to_numpy()
            rs = pd.Series(np.arange(len(us)), index=us.Glance_ID).loc[ids].to_numpy()
            rc = pd.Series(np.arange(len(ucv)), index=ucv.Glance_ID).loc[ids].to_numpy()
            secs = us.sector.to_numpy()[rs]
            bl, binv = np.unique(zt.block, return_inverse=True); nb = len(bl)
            W = np.vstack([np.ones(nb)] + [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
            Ms = [np.vstack([np.ones(R)] + [np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R for _ in range(3)]
            for c in CLF:
                def preds(cond, fs):
                    if cond == "zone":
                        return pt[f"{zone}|{fs}|{c}"]
                    if cond == "sector":
                        out = np.empty((len(ids), R), np.int8)
                        for sec in ["west", "centre", "east"]:
                            sel = secs == sec
                            if sel.any():
                                allsec = np.flatnonzero(us.sector.to_numpy() == sec)
                                pos = pd.Series(np.arange(len(allsec)), index=allsec).loc[rs[sel]].to_numpy()
                                out[sel] = ps[f"{sec}|{fs}|{c}"][pos]
                        return out
                    return pcv[f"{fs}|{c}|20"][rc]
                vals = {}
                for i, cond in enumerate(["cv", "sector", "zone"]):
                    vals[cond] = {fs: recall_ba(preds(cond, fs) == cls[:, None], cls, W, Ms[i]) for fs in IDX + ["F4_AEF"]}
                best = max(IDX, key=lambda f: vals["zone"][f][0])
                g = {cond: vals[cond]["F4_AEF"] - vals[cond][best] for cond in vals}
                for cond in ["cv", "sector", "zone"]:
                    mrows.append(dict(task=task, zone=zone, clf=c, condition=cond, baseline=best, gain=g[cond][0],
                                      ci_low=np.percentile(g[cond][1:], 2.5), ci_high=np.percentile(g[cond][1:], 97.5)))
                d = g["sector"][1:] - g["zone"][1:]
                mrows.append(dict(task=task, zone=zone, clf=c, condition="sector - zone", baseline=best, gain=g["sector"][0] - g["zone"][0],
                                  ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5)))
        print("C", task, "done", flush=True)
    pd.DataFrame(srows).to_csv(V6 / "table_sector_boot_n20.csv", index=False)
    pd.DataFrame(mrows).to_csv(V6 / "table_matched_transfer_n20.csv", index=False)


def part_e():
    """Context (texture) and Level-1C baselines from 07_context_l1c_extraction.js, same draws and assignments."""
    rng = np.random.default_rng(20261219); rows = []; check = []
    PAIRS = {"F4 - F6_TEX": ("F4_AEF", "F6_TEX"), "F6_TEX - F6": ("F6_TEX", "F6_MULTI"), "F4 - F6_L1C": ("F4_AEF", "F6_L1C"),
             "F4 - F3_L1C": ("F4_AEF", "F3_L1C"), "F3_L1C - F3": ("F3_L1C", "F3_S2-FULL"), "F6_L1C - F6": ("F6_L1C", "F6_MULTI")}
    for task in ["lc4", "bare", "lc5"]:
        U = [pd.read_csv(V6 / f"units_cv_s{s}_{task}.csv") for s in SEEDS]
        cls = U[0].class_id.to_numpy(); blocks, binv = np.unique(U[0].block, return_inverse=True); nb = len(blocks)
        P = []
        for s in SEEDS:
            a, e = np.load(V6 / f"pred_cv_s{s}_{task}.npz"), np.load(V6 / f"pred_extra_s{s}_{task}.npz")
            d = {k: a[k] for k in a.files}
            for k in e.files:
                if k in d:
                    check.append(dict(task=task, seed=s, key=k, mismatch=float((d[k] != e[k]).mean())))
                else:
                    d[k] = e[k]
            P.append(d)
        R = 20; A = len(SEEDS)
        Wb = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
        Mr = np.vstack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32) / R
        Va = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
        one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, R), np.float32) / R
        cache = {}
        def get(key):
            if key not in cache:
                pa, da = [], []
                for a in range(A):
                    Ck = P[a][key] == cls[:, None]; fold = U[a].fold.to_numpy()
                    pa.append(ba_boot(Ck, cls, fold, one_w, one_m)[0]); da.append(ba_boot(Ck, cls, fold, Wb, Mr))
                cache[key] = (np.array(pa), (np.vstack(da).T * Va).sum(1))
            return cache[key]
        for c in CLF:
            for lab, (x, y) in PAIRS.items():
                tmp = []
                for n in NB:
                    px, dx = get(f"{x}|{c}|{n}"); py, dy = get(f"{y}|{c}|{n}")
                    pa = px - py; d = dx - dy
                    p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                    tmp.append(dict(task=task, clf=c, contrast=lab, n=n, mean_diff=pa.mean(), sd_assign=pa.std(ddof=1), assign_pos=int((pa > 0).sum()),
                                    ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), p=p, ba_x=px.mean(), ba_y=py.mean()))
                for t, q in zip(tmp, holm([t["p"] for t in tmp])):
                    t["p_holm"] = q; rows.append(t)
        print("E", task, "done", flush=True)
    pd.DataFrame(rows).to_csv(V6 / "table_contrasts_extra.csv", index=False)
    pd.DataFrame(check).to_csv(V6 / "check_extra_vs_cv.csv", index=False)


if __name__ == "__main__":
    import sys
    for part in (sys.argv[1:] or ["a", "b", "c"]):
        {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[part]()
