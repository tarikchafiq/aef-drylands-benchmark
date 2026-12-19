"""Zone transfer (no target labels) over ten seeds (7-16): F4 minus the best index set and minus F6,
balanced accuracy on the held-out zone; interval from a bootstrap over the zone's 25 km blocks and over
seed x repetition cells. Inputs: results/v7/pred_adapt_* (seed 7, k=0) and pred_transfer_s<seed>_*."""
import numpy as np, pandas as pd
from pathlib import Path
V7 = Path("../results/v7"); B = 2000
IDX = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]; FS = IDX + ["F6_MULTI", "F4_AEF"]
rng = np.random.default_rng(20261222); rows = []; per_seed = []
for task in ["lc4", "bare", "lc5"]:
    u = pd.read_csv(V7 / f"units_adapt_{task}.csv")
    files = [(7, np.load(V7 / f"pred_adapt_{task}.npz"))] + [(s, np.load(V7 / f"pred_transfer_s{s}_{task}.npz")) for s in range(8, 17)]
    for zone in sorted(u.site.unique()):
        zt = u[u.site == zone].reset_index(drop=True); cls = zt.class_id.to_numpy()
        bl, binv = np.unique(zt.block, return_inverse=True); nb = len(bl)
        for c in ["lr", "knn"]:
            P = {fs: np.hstack([f[f"{zone}|0|{fs}|{c}"] for _, f in files]) for fs in FS}   # units x (10 seeds * 20 reps)
            R = P["F4_AEF"].shape[1]
            W = np.vstack([np.ones(nb)] + [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
            M = np.vstack([np.ones(R)] + [np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(B)]).astype(np.float32)
            v = {}
            for fs in FS:
                pr = P[fs]; valid = (pr >= 0).astype(np.float32); corr = ((pr == cls[:, None]) & (pr >= 0)).astype(np.float32)
                rec = []
                for kk in np.unique(cls):
                    ix = cls == kk
                    num = ((W[:, ix] @ corr[ix]) * M).sum(1); den = ((W[:, ix] @ valid[ix]) * M).sum(1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rec.append(num / den)
                v[fs] = np.nanmean(np.vstack(rec), axis=0)
                # per-seed point estimate
                for si, (s, _) in enumerate(files):
                    sl = slice(si * 20, (si + 1) * 20); r2 = []
                    for kk in np.unique(cls):
                        ix = cls == kk; den = valid[ix, sl].sum()
                        r2.append(corr[ix, sl].sum() / den if den else np.nan)
                    per_seed.append(dict(task=task, zone=zone, clf=c, seed=s, fs=fs, ba=np.nanmean(r2)))
            best = max(IDX, key=lambda f: v[f][0])
            for base, lab in [(best, "F4 - best"), ("F6_MULTI", "F4 - F6")]:
                d = v["F4_AEF"][1:] - v[base][1:]
                rows.append(dict(task=task, zone=zone, clf=c, contrast=lab, baseline=base, f4=v["F4_AEF"][0], base_ba=v[base][0],
                                 gain=v["F4_AEF"][0] - v[base][0], ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5)))
T = pd.DataFrame(rows); S = pd.DataFrame(per_seed)
S = S.pivot_table(index=["task", "zone", "clf", "seed"], columns="fs", values="ba").reset_index()
for i, r in T.iterrows():
    g = S[(S.task == r.task) & (S.zone == r.zone) & (S.clf == r.clf)]
    d = g["F4_AEF"] - g[r.baseline]
    T.loc[i, "seed_min"] = d.min(); T.loc[i, "seed_max"] = d.max(); T.loc[i, "seeds_pos"] = int((d > 0).sum())
T.to_csv(V7 / "table_transfer_seeds.csv", index=False)
print(T.round(3).to_string())
