"""Markdown tables for manuscript v4 and its supplementary material (read from results/v4, results/final_v3)."""
import numpy as np, pandas as pd, glob, os
R4, R3 = "../results/v4", "../results/final_v3"
TN = {"lc4": "Four classes", "bare": "Barren vs vegetated", "lc5": "Five classes"}
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF", "F4_PCA20", "F5_AEF+IDX"]
SH = {"F1_IDX-ANN": "F1", "F2_IDX-TS": "F2", "F3_S2-FULL": "F3", "F6_MULTI": "F6", "F4_AEF": "F4", "F4_PCA20": "F4-PCA20", "F5_AEF+IDX": "F5"}
neg = lambda x: x.replace("-0.", "−0.")
out = {}
means = pd.read_csv(f"{R4}/table_pooled_means.csv").set_index(["task", "clf", "n"])

def bal_table(clf, budgets):
    L = ["| Task | *n* | " + " | ".join(SH[f] for f in FS) + " |", "|--------------|-----|" + "------|" * len(FS)]
    for t in ["lc4", "bare", "lc5"]:
        for i, n in enumerate(budgets):
            g = means.loc[(t, clf, n)]; best = g[FS].max()
            L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(f"**{g[f]:.3f}**" if abs(g[f] - best) < 1e-12 else f"{g[f]:.3f}" for f in FS) + " |")
    return "\n".join(L)
out["T5"] = bal_table("lr", [5, 20, 50])

k = pd.read_csv(f"{R4}/table_contrasts_v4.csv")
def cell(r, ci=True):
    ps = "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
    s = f"{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], *p* = {ps}, {r.units_positive}/{r.units}" if ci else f"{r.mean_diff:+.3f} ({ps})"
    return neg(f"**{s}**" if (r.p_holm < 0.05 and r.mean_diff > 0) else s)
L = ["| Task | *n* | Logistic regression | k-nearest neighbours | Random forest |", "|----------|----|-------------------------|-------------------------|-------------------------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([2, 5, 10, 20, 50]):
        L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(cell(k[(k.task == t) & (k.clf == c) & (k.n == n) & (k.contrast == 'F4 - strongest')].iloc[0]) for c in ["lr", "knn", "rf"]) + " |")
out["T6"] = "\n".join(L)

L = ["| Task | *n* | F4 − F6, LR | F4 − F6, kNN | F4 − F6, RF | F4-PCA20 − F3, LR | F4-PCA20 − F3, kNN | F4-PCA20 − F3, RF |", "|------------|----|----------------|----------------|----------------|----------------|----------------|----------------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([5, 20, 50]):
        cells = [cell(k[(k.task == t) & (k.clf == c) & (k.n == n) & (k.contrast == con)].iloc[0], False) for con in ["F4 - F6", "PCA20 - F3"] for c in ["lr", "knn", "rf"]]
        L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(cells) + " |")
out["T7"] = "\n".join(L)

tz = pd.read_csv(f"{R3}/table_transfer_lr_n20.csv")
sec = pd.read_csv(f"{R4}/runs_sector.csv"); sec = sec[(sec.clf == "lr") & (sec.n == 20)]
sg = sec.groupby(["task", "sector", "featureset"]).bal_acc.mean().unstack()
sg["best_index"] = sg[["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]].max(axis=1)
ZN = {"hyperarid": "Hyperarid zone", "arid": "Arid zone", "semiarid_dry_subhumid": "Semi-arid + dry sub-humid zone",
      "west": "West sector (< 0° E)", "centre": "Centre sector (0–20° E)", "east": "East sector (≥ 20° E)"}
L = ["| Task | Held out | Best index set | F6 | F4 | F4 − best index | F6 − best index |", "|--------------|------------------------|--------|--------|--------|---------|---------|"]
for t in ["lc4", "bare", "lc5"]:
    first = True
    for z in ["hyperarid", "arid", "semiarid_dry_subhumid"]:
        r = tz[(tz.task == t) & (tz.target_site == z)].iloc[0]
        L.append(neg(f"| {TN[t] if first else ''} | {ZN[z]} | {r.best_index:.3f} | {r.F6_MULTI:.3f} | {r.F4_AEF:.3f} | {r['F4-best']:+.3f} | {r['F6-best']:+.3f} |")); first = False
    for z in ["west", "centre", "east"]:
        r = sg.loc[(t, z)]
        L.append(neg(f"| | {ZN[z]} | {r.best_index:.3f} | {r.F6_MULTI:.3f} | {r.F4_AEF:.3f} | {r.F4_AEF - r.best_index:+.3f} | {r.F6_MULTI - r.best_index:+.3f} |"))
out["T8"] = "\n".join(L)

# T9 robustness (n = 20)
def diffs(df, clf="lr", n=20, f6="F6_MULTI", f4="F4_AEF"):
    d = df[(df.clf == clf) & (df.n == n)]
    if "site" in d and (d.site == "ALL").any():
        d = d[d.site == "ALL"]
    g = d.groupby(["task", "featureset"]).bal_acc.mean().unstack()
    res = {}
    for t in ["lc4", "bare", "lc5"]:
        if t not in g.index: continue
        r = g.loc[t]; idx = [c for c in ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"] if c in r.index and not np.isnan(r[c])]
        res[t] = (r[f4] - max(r[i] for i in idx) if idx else np.nan, r[f4] - r[f6] if f6 in r.index else np.nan)
    return res
rows = []
v3 = pd.read_csv(f"{R3}/learning_curves_runs.csv")
rows.append(("Main analysis, zone-level scores (0 km buffer)", diffs(v3)))
main = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R4}/learning_curves_runs_main_*.csv")])
rows.append(("Main analysis, whole-fold scores", diffs(main)))
b = pd.read_csv(f"{R4}/runs_buffer.csv")
for bk in [25, 50, 100]:
    rows.append((f"Buffer {bk} km (zone-level scores)", diffs(b[b.buffer_km == bk])))
cpl = pd.read_csv(f"{R4}/runs_complete.csv")
rows.append(("Complete-season units only (2,342)", diffs(cpl)))
if os.path.exists(f"{R4}/runs_f6interp.csv"):
    fi = pd.read_csv(f"{R4}/runs_f6interp.csv")
    g = fi[(fi.clf == "lr") & (fi.n == 20)].groupby(["task", "featureset"]).bal_acc.mean().unstack()
    rows.append(("F6 with gaps filled from adjacent quarters", {t: (np.nan, g.loc[t, "F4_AEF"] - g.loc[t, "F6_INTERP"]) for t in g.index}))
nm = pd.read_csv(f"{R4}/runs_norm.csv")
g = nm[(nm.clf == "lr") & (nm.n == 20)].groupby(["task", "featureset"]).bal_acc.mean().unstack()
rows.append(("Renormalised embeddings: F4 renormalised − F4", {t: (g.loc[t, "F4_NORM"] - g.loc[t, "F4_AEF"], np.nan) for t in g.index}))
if os.path.exists(f"{R4}/runs_tuned.csv"):
    tu = pd.read_csv(f"{R4}/runs_tuned.csv")
    for c, lab in [("lr_cv", "Tuned logistic regression"), ("knn_cv", "Tuned k-nearest neighbours"), ("hgb", "Gradient boosting")]:
        d = tu[(tu.clf == c) & (tu.n == 20)].groupby(["task", "featureset"]).bal_acc.mean().unstack()
        rows.append((lab + " (zone-level, 10 repetitions)", {t: (d.loc[t, "F4_AEF"] - d.loc[t, ["F2_IDX-TS", "F3_S2-FULL"]].max(), d.loc[t, "F4_AEF"] - d.loc[t, "F6_MULTI"]) for t in d.index}))
f = lambda x: "–" if (x is None or np.isnan(x)) else neg(f"{x:+.3f}")
L = ["| Check | Four classes: F4 − best index | Four classes: F4 − F6 | Binary: F4 − best index | Binary: F4 − F6 | Five classes: F4 − best index | Five classes: F4 − F6 |", "|-------------------------|--------|--------|--------|--------|--------|--------|"]
for lab, r in rows:
    L.append(f"| {lab} | " + " | ".join(f(r.get(t, (np.nan, np.nan))[j]) for t in ["lc4", "bare", "lc5"] for j in (0, 1)) + " |")
out["T9"] = "\n".join(L)
pd.DataFrame([(lab, t, *r[t]) for lab, r in rows for t in r], columns=["check", "task", "F4_minus_best", "F4_minus_F6"]).to_csv(f"{R4}/table_robustness.csv", index=False)

# ---- supplementary
S = {}
mf = main[main.site == "ALL"].groupby(["task", "clf", "n", "featureset"]).macro_f1.mean().unstack()
L = ["| Task | *n* | " + " | ".join(SH[f] for f in FS) + " |", "|--------------|-----|" + "------|" * len(FS)]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([5, 20, 50]):
        g = mf.loc[(t, "lr", n)]; L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(f"{g[x]:.3f}" for x in FS) + " |")
S["S3"] = "\n".join(L)
L = []
for c, lab in [("lr", "Logistic regression"), ("knn", "k-nearest neighbours"), ("rf", "Random forest (mean of zone-level scores)")]:
    L.append(f"\n*{lab}*\n"); L.append("| Task | *n* | " + " | ".join(SH[f] for f in FS) + " |"); L.append("|--------------|-----|" + "------|" * len(FS))
    for t in ["lc4", "bare", "lc5"]:
        for i, n in enumerate([2, 5, 10, 20, 50]):
            g = means.loc[(t, c, n)]; L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(f"{g[x]:.3f}" for x in FS) + " |")
S["S4"] = "\n".join(L)
cc = pd.read_csv(f"{R3}/table_class_counts_zone_fold.csv")
CN = {"lc4": ["Barren", "Herb.", "Shrub", "Trees"], "lc5": ["Barren", "Herb.", "Shrub", "Trees", "Built-up"], "bare": ["Vegetated", "Barren"]}
ZS = {"hyperarid": "Hyperarid", "arid": "Arid", "semiarid_dry_subhumid": "Semi-arid + dry sub-humid"}
L = []
for t in ["lc4", "lc5", "bare"]:
    g = cc[cc.task == t]; cols = [str(i) for i in range(len(CN[t]))]
    L.append(f"\n*{TN[t]}*\n"); L.append("| Zone | Test fold | " + " | ".join(CN[t]) + " |"); L.append("|---------------------|----|" + "-----|" * len(cols))
    for _, r in g.iterrows():
        L.append(f"| {ZS[r.site]} | {int(r.fold) + 1} | " + " | ".join(str(int(r[c])) if not pd.isna(r[c]) else "0" for c in cols) + " |")
S["S5"] = "\n".join(L)
cm = pd.read_csv(f"{R4}/confusion_by_zone.csv")
L = []
for t, fss in [("lc4", ["F3_S2-FULL", "F4_AEF"]), ("lc5", ["F3_S2-FULL", "F6_MULTI", "F4_AEF"])]:
    for fs in fss:
        for z in (["ALL"] + list(ZS)) if t == "lc4" else ["ALL"]:
            d = cm[(cm.task == t) & (cm.featureset == fs)]
            if z != "ALL": d = d[d.zone == z]
            m = d.groupby(["true", "pred"])["count"].sum().unstack(fill_value=0)
            L.append(f"\n*{TN[t]}, {SH[fs]}, {'all zones' if z == 'ALL' else ZS[z]}* (row %, true class in rows)\n")
            L.append("| True \\ predicted | " + " | ".join(CN[t]) + " | Units |"); L.append("|-------------|" + "-----|" * (len(CN[t]) + 1))
            for i in m.index:
                tot = m.loc[i].sum()
                if tot == 0: continue
                L.append(f"| {CN[t][i]} | " + " | ".join(f"{100 * m.loc[i, j] / tot:.0f}" for j in m.columns) + f" | {tot // 20} |")
S["S6"] = "\n".join(L)
S["S7"] = neg(open(f"{R3}/TABLE5.md").read())
for kk, v in {**out, **S}.items():
    open(f"{R4}/{kk}.md", "w").write(v)
print(out["T9"])
