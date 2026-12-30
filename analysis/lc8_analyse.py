"""Exploratory eight-class task: refit-based inference (same estimator as analyse_v6 / confirm_analyse).
Outputs results/lc8/<region>/table_lc8_curves.csv, table_lc8_contrasts.csv, table_lc8_perclass_n20.csv."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_v6 import ba_boot, holm
from lc8_run import FS, CLF, NAMES8

ROOT = Path(__file__).resolve().parents[1]
import os
SEEDS = [int(s) for s in os.environ["LC8_SEEDS"].split(",")] if os.environ.get("LC8_SEEDS") else list(range(2026, 2036)); B = 2000


def analyse(region):
    R = ROOT / "results" / "lc8" / region
    design = json.load(open(R / "design.json")); NB = design["budgets_kept"]
    U = [pd.read_csv(R / f"units_s{s}.csv") for s in SEEDS]
    P = [np.load(R / f"pred_s{s}.npz") for s in SEEDS]
    cls = U[0].class_id.to_numpy(); blocks, binv = np.unique(U[0].block, return_inverse=True); nb = len(blocks)
    rng = np.random.default_rng(20261221); Rr = 20; A = len(SEEDS)
    Wb = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
    Mr = np.vstack([np.bincount(rng.integers(0, Rr, Rr), minlength=Rr) for _ in range(B)]).astype(np.float32) / Rr
    Va = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
    one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, Rr), np.float32) / Rr
    point, draws, curves, pc = {}, {}, [], []
    for c in CLF:
        for n in NB:
            for fs in FS:
                key = f"{fs}|{c}|{n}"; pa, da = [], []
                for a in range(A):
                    pred = P[a][key]; Ck = pred == cls[:, None]; fold = U[a].fold.to_numpy()
                    pa.append(ba_boot(Ck, cls, fold, one_w, one_m)[0]); da.append(ba_boot(Ck, cls, fold, Wb, Mr))
                    if n == 20 and c == "lr":
                        for k in range(8):
                            tp = ((pred == k) & (cls[:, None] == k)).sum(); fp = ((pred == k) & (cls[:, None] != k)).sum(); fn = ((pred != k) & (cls[:, None] == k)).sum()
                            pc.append(dict(featureset=fs, seed=SEEDS[a], cls=NAMES8[k], f1=2 * tp / max(2 * tp + fp + fn, 1),
                                           recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1)))
                point[key] = np.array(pa); draws[key] = (np.vstack(da).T * Va).sum(1)
                curves.append(dict(region=region, clf=c, n=n, featureset=fs, bal_acc=point[key].mean(), sd_assign=point[key].std(ddof=1)))
    rows = []
    for c in CLF:
        for lab in ["F4 - strongest", "F4 - F6"]:
            tmp = []
            for n in NB:
                m = {fs: point[f"{fs}|{c}|{n}"].mean() for fs in FS}
                base = ("F2_IDX-TS" if m["F2_IDX-TS"] >= m["F3_S2-FULL"] else "F3_S2-FULL") if lab == "F4 - strongest" else "F6_MULTI"
                pa = point[f"F4_AEF|{c}|{n}"] - point[f"{base}|{c}|{n}"]; d = draws[f"F4_AEF|{c}|{n}"] - draws[f"{base}|{c}|{n}"]
                p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                tmp.append(dict(region=region, clf=c, contrast=lab, n=n, baseline=base, mean_diff=pa.mean(), assign_pos=int((pa > 0).sum()),
                                ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), p=p))
            for t, q in zip(tmp, holm([t["p"] for t in tmp])):
                t["p_holm"] = q; rows.append(t)
    pd.DataFrame(curves).to_csv(R / "table_lc8_curves.csv", index=False)
    T = pd.DataFrame(rows); T.to_csv(R / "table_lc8_contrasts.csv", index=False)
    if pc:
        pd.DataFrame(pc).groupby(["featureset", "cls"])[["f1", "recall", "precision"]].mean().reset_index().to_csv(R / "table_lc8_perclass_n20.csv", index=False)
    print(design); print(pd.DataFrame(curves).pivot_table(index=["clf", "featureset"], columns="n", values="bal_acc").round(3)); print(T.round(3).to_string())


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyse(r)
