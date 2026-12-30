"""Labels per class that a baseline needs to reach the balanced accuracy of the embeddings (F4) at n labels per class.
Log-linear interpolation between budgets; '>50' when the baseline never reaches it within 2-50 labels per class.
Inputs: refit-based mean curves (ten assignments). Output: results/table_label_equivalence.csv"""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
NB = np.array([2, 5, 10, 20, 50])

def curves():
    a = pd.read_csv(R / "v6/table_ba_per_assignment.csv").groupby(["task", "clf", "featureset", "n"]).bal_acc.mean().reset_index()
    a["region"] = "north"
    x = pd.read_csv(R / "v6/table_contrasts_extra.csv"); x = x[x.contrast == "F4 - F6_L1C"]
    f4 = a[a.featureset == "F4_AEF"].set_index(["task", "clf", "n"]).bal_acc
    l1 = x.set_index(["task", "clf", "n"]).mean_diff
    add = (f4 - l1).dropna().reset_index(name="bal_acc"); add["featureset"] = "F6_L1C"; add["region"] = "north"
    c = pd.read_csv(R / "confirm/table_confirm_curves.csv"); c["region"] = "south"
    out = [a, add, c[["task", "clf", "featureset", "n", "bal_acc", "region"]]]
    for reg in ["north", "south"]:
        p = R / "lc8" / reg / "table_lc8_curves.csv"
        if p.exists():
            d = pd.read_csv(p); d["task"] = "lc8"; out.append(d[["task", "clf", "featureset", "n", "bal_acc", "region"]])
    return pd.concat(out, ignore_index=True)

def needed(base_n, base_y, target):
    if target <= base_y[0]: return base_n[0], "<="
    for i in range(1, len(base_n)):
        if base_y[i] >= target:
            y0, y1 = base_y[i - 1], base_y[i]; t = (target - y0) / (y1 - y0) if y1 > y0 else 1
            return float(np.exp(np.log(base_n[i - 1]) + t * (np.log(base_n[i]) - np.log(base_n[i - 1])))), "="
    return np.nan, ">"

if __name__ == "__main__":
    C = curves(); rows = []
    for (reg, task, clf), g in C.groupby(["region", "task", "clf"]):
        m = g.pivot_table(index="featureset", columns="n", values="bal_acc")
        ns = np.array([n for n in NB if n in m.columns])
        strongest = {n: ("F2_IDX-TS" if m.loc["F2_IDX-TS", n] >= m.loc["F3_S2-FULL", n] else "F3_S2-FULL") for n in ns}
        for base in ["strongest", "F6_MULTI", "F6_L1C"]:
            if base != "strongest" and base not in m.index: continue
            for n in ns:
                if n == ns[-1]: continue
                bname = strongest[n] if base == "strongest" else base
                by = m.loc[bname, ns].to_numpy(); target = m.loc["F4_AEF", n]
                v, flag = needed(ns, by, target)
                rows.append(dict(region=reg, task=task, clf=clf, baseline=base, baseline_set=bname, n_aef=int(n), aef_ba=target,
                                 n_baseline=v, flag=flag, baseline_max=by[-1], n_max=int(ns[-1])))
    T = pd.DataFrame(rows); T.to_csv(R / "table_label_equivalence.csv", index=False)
    pd.set_option("display.width", 220); print(T.round(3).to_string())
