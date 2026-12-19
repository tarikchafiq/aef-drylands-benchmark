"""Primary test of the pre-registered protocol (osf.io/m4r5y), applied without change.
Contrast: F4 minus the strongest index-based set (F2 or F3, higher mean for that task, budget and classifier).
Refit-based inference: mean over ten assignments; 95% interval and two-sided p from a bootstrap over 25 km
blocks, assignments and repetitions (2,000 replicates); Holm across the analysed budgets within task x
classifier. Decision: H1 confirmed for a task if the difference is positive with Holm-adjusted p < 0.05 at
10 and 20 labels per class (and 50 if analysed) for both classifiers; partly confirmed if for one only.
Secondary: F4 - F6, F4 - F6-L1C, F4 - F3-L1C; binary task. Outputs in results/confirm."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyse_v6 import ba_boot, holm

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results" / "confirm"
SEEDS = list(range(2026, 2036)); B = 2000; CLF = ["lr", "knn"]
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F4_AEF", "F6_MULTI", "F3_L1C", "F6_L1C"]
design = json.load(open(R / "design.json"))
rng = np.random.default_rng(20261218); rows, curves = [], []
for task in ["lc5", "lc4", "bare"]:
    NB = design["budgets_kept"][task]
    U = [pd.read_csv(R / f"units_s{s}_{task}.csv") for s in SEEDS]
    assert all((u.Glance_ID == U[0].Glance_ID).all() for u in U)
    cls = U[0].class_id.to_numpy(); blocks, binv = np.unique(U[0].block, return_inverse=True); nb = len(blocks)
    P = [np.load(R / f"pred_s{s}_{task}.npz") for s in SEEDS]; Rr = 20; A = len(SEEDS)
    Wb = np.vstack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)]).astype(np.float32)[:, binv]
    Mr = np.vstack([np.bincount(rng.integers(0, Rr, Rr), minlength=Rr) for _ in range(B)]).astype(np.float32) / Rr
    Va = np.vstack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]).astype(np.float32) / A
    one_w = np.ones((1, len(cls)), np.float32); one_m = np.ones((1, Rr), np.float32) / Rr
    point, draws = {}, {}
    for c in CLF:
        for n in NB:
            for fs in FS:
                key = f"{fs}|{c}|{n}"; pa, da = [], []
                for a in range(A):
                    Ck = P[a][key] == cls[:, None]; fold = U[a].fold.to_numpy()
                    pa.append(ba_boot(Ck, cls, fold, one_w, one_m)[0]); da.append(ba_boot(Ck, cls, fold, Wb, Mr))
                point[key] = np.array(pa); draws[key] = (np.vstack(da).T * Va).sum(1)
                curves.append(dict(task=task, clf=c, n=n, featureset=fs, bal_acc=point[key].mean(), sd_assign=point[key].std()))
        print(task, c, "done", flush=True)
    for c in CLF:
        for lab in ["F4 - strongest", "F4 - F6", "F4 - F6_L1C", "F4 - F3_L1C"]:
            tmp = []
            for n in NB:
                m = {fs: point[f"{fs}|{c}|{n}"].mean() for fs in FS}
                base = {"F4 - strongest": "F2_IDX-TS" if m["F2_IDX-TS"] >= m["F3_S2-FULL"] else "F3_S2-FULL",
                        "F4 - F6": "F6_MULTI", "F4 - F6_L1C": "F6_L1C", "F4 - F3_L1C": "F3_L1C"}[lab]
                pa = point[f"F4_AEF|{c}|{n}"] - point[f"{base}|{c}|{n}"]; d = draws[f"F4_AEF|{c}|{n}"] - draws[f"{base}|{c}|{n}"]
                p = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
                tmp.append(dict(task=task, clf=c, contrast=lab, n=n, baseline=base, mean_diff=pa.mean(), assign_pos=int((pa > 0).sum()),
                                ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), p=p))
            adj = holm([t["p"] for t in tmp])
            for t, a_ in zip(tmp, adj):
                t["p_holm"] = a_; rows.append(t)
T = pd.DataFrame(rows); T.to_csv(R / "table_confirm_contrasts.csv", index=False)
pd.DataFrame(curves).to_csv(R / "table_confirm_curves.csv", index=False)
verdict = {}
for task in ["lc5", "lc4"]:
    NB = design["budgets_kept"][task]; need = [n for n in (10, 20, 50) if n in NB]
    ok = {}
    for c in CLF:
        g = T[(T.task == task) & (T.clf == c) & (T.contrast == "F4 - strongest") & (T.n.isin(need))]
        ok[c] = bool(len(g) == len(need) and ((g.mean_diff > 0) & (g.p_holm < 0.05)).all())
    verdict[task] = {"budgets_tested": need, "per_classifier": ok,
                     "verdict": "confirmed" if all(ok.values()) else ("partly confirmed" if any(ok.values()) else "not confirmed")}
json.dump(verdict, open(R / "verdict.json", "w"), indent=1)
print(json.dumps(verdict, indent=1)); print(T.round(3).to_string())
