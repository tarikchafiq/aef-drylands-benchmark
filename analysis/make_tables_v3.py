"""Build markdown tables for manuscript v3 directly from results/final_v3."""
import pandas as pd
R = "../results/final_v3"
c = pd.read_csv(f"{R}/table_learning_curves.csv")
k = pd.read_csv(f"{R}/table_paired_contrasts.csv")
h = pd.read_csv(f"{R}/table_h1_h2.csv")
TN = {"lc4": "Four classes", "bare": "Barren vs vegetated", "lc5": "Five classes"}
FS = ["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF", "F4_PCA20", "F5_AEF+IDX"]
out = {}
# Table 4: balanced accuracy LR
L = ["| Task | *n* | F1 | F2 | F3 | F6 | F4 | F4-PCA20 | F5 |", "|------------------|----|------|------|------|------|------|------|------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([5, 20, 50]):
        g = c[(c.task == t) & (c.clf == "lr") & (c.n == n)].set_index("featureset")["mean"]
        best = g[FS].max()
        cells = [f"**{g[f]:.3f}**" if abs(g[f] - best) < 1e-12 else f"{g[f]:.3f}" for f in FS]
        L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(cells) + " |")
out["TABLE4"] = "\n".join(L)
# Table 5: F4 - strongest index (rule), with CI and Holm p
def fmt(d, lo, hi, p):
    ps = "<0.001" if p < 0.001 else f"{p:.3f}"
    s = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] ({ps})"
    return f"**{s}**" if (p < 0.05 and d > 0) else s
L = ["| Task | *n* | Logistic regression | k-nearest neighbours | Random forest |", "|----------------|----|----------------------|----------------------|----------------------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([2, 5, 10, 20, 50]):
        cells = []
        for clf in ["lr", "knn", "rf"]:
            base = h[(h.task == t) & (h.clf == clf) & (h.n == n)].strongest.iloc[0]
            r = k[(k.task == t) & (k.clf == clf) & (k.n == n) & (k.contrast == f"F4_AEF - {base}")].iloc[0]
            cells.append(fmt(r.mean_diff, r.ci_low, r.ci_high, r.p_holm))
        L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(cells) + " |")
out["TABLE5"] = "\n".join(L)
# Table 6: F4 - F6 and F4_PCA20 - F3
L = ["| Task | *n* | F4 − F6, LR | F4 − F6, kNN | F4 − F6, RF | F4-PCA20 − F3, LR | F4-PCA20 − F3, kNN | F4-PCA20 − F3, RF |", "|------------|----|----------------|----------------|----------------|----------------|----------------|----------------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, n in enumerate([5, 20, 50]):
        cells = []
        for con in ["F4_AEF - F6_MULTI", "F4_PCA20 - F3_S2-FULL"]:
            for clf in ["lr", "knn", "rf"]:
                r = k[(k.task == t) & (k.clf == clf) & (k.n == n) & (k.contrast == con)].iloc[0]
                ps = "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
                s = f"{r.mean_diff:+.3f} ({ps})"
                cells.append(f"**{s}**" if (r.p_holm < 0.05 and r.mean_diff > 0) else s)
        L.append(f"| {TN[t] if i == 0 else ''} | {n} | " + " | ".join(cells) + " |")
out["TABLE6"] = "\n".join(L)
# Table 7: transfer
tt = pd.read_csv(f"{R}/table_transfer_lr_n20.csv")
ZN = {"hyperarid": "Hyperarid", "arid": "Arid", "semiarid_dry_subhumid": "Semi-arid + dry sub-humid"}
L = ["| Task | Held-out zone | Best index set | F6 | F4 | F5 | F4 − best index | F6 − best index |", "|----------------|----------------------|--------|--------|--------|--------|--------|--------|"]
for t in ["lc4", "bare", "lc5"]:
    for i, z in enumerate(["hyperarid", "arid", "semiarid_dry_subhumid"]):
        r = tt[(tt.task == t) & (tt.target_site == z)].iloc[0]
        L.append(f"| {TN[t] if i == 0 else ''} | {ZN[z]} | {r.best_index:.3f} | {r.F6_MULTI:.3f} | {r.F4_AEF:.3f} | {r['F5_AEF+IDX']:.3f} | {r['F4-best']:+.3f} | {r['F6-best']:+.3f} |")
out["TABLE7"] = "\n".join(L)
for key, v in out.items():
    open(f"{R}/{key}.md", "w").write(v)
print(out["TABLE4"]); print(); print(out["TABLE5"][:900])
