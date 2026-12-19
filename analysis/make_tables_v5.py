"""Markdown tables 6, 7 and S9 of manuscript v5 from results/v5 and results/v4."""
import pandas as pd

V5 = "../results/v5"
K = pd.read_csv(f"{V5}/table_contrasts_boot.csv"); C4 = pd.read_csv("../results/v4/table_contrasts_v4.csv")
TASKS = [("lc4", "Four classes"), ("bare", "Barren vs vegetated"), ("lc5", "Five classes")]; NB = [2, 5, 10, 20, 50]
fp = lambda p: "*p* < 0.005" if p < 0.005 else f"*p* = {p:.3f}"
s = lambda x: f"{x:+.3f}".replace("-", "−")


def cell(r, up=None):
    t = f"{s(r.mean_diff)} [{s(r.ci_low)}, {s(r.ci_high)}], {fp(r.p_holm)}" + (f", {up}" if up else "")
    return f"**{t}**" if (r.p_holm < 0.05 and r.mean_diff > 0) else t


L = ["| Task | *n* | Logistic regression | k-nearest neighbours | Random forest (corrected t-test) |", "|---|---|---|---|---|"]
for t, name in TASKS:
    for i, n in enumerate(NB):
        row = [name if i == 0 else "", str(n)]
        for c in ["lr", "knn"]:
            r = K[(K.task == t) & (K.clf == c) & (K.contrast == "F4 - strongest") & (K.n == n)].iloc[0]
            u = C4[(C4.task == t) & (C4.clf == c) & (C4.contrast == "F4 - strongest") & (C4.n == n)].iloc[0]
            row.append(cell(r, f"{int(u.units_positive)}/{int(u.units)}"))
        u = C4[(C4.task == t) & (C4.clf == "rf") & (C4.contrast == "F4 - strongest") & (C4.n == n)].iloc[0]
        row.append(cell(u, f"{int(u.units_positive)}/{int(u.units)}")); L.append("| " + " | ".join(row) + " |")
open(f"{V5}/T6.md", "w").write("\n".join(L) + "\n")

L = ["| Task | *n* | F4 − F6, LR | F4 − F6, kNN | F4 − F6+CTX, LR | F4 − F6+CTX, kNN | F4-PCA20 − F3, LR | F4-PCA20 − F3, kNN |", "|---|---|---|---|---|---|---|---|"]
for t, name in TASKS:
    for i, n in enumerate([5, 20, 50]):
        row = [name if i == 0 else "", str(n)]
        for lab in ["F4 - F6", "F4 - F6_CTX", "PCA20 - F3"]:
            for c in ["lr", "knn"]:
                r = K[(K.task == t) & (K.clf == c) & (K.contrast == lab) & (K.n == n)].iloc[0]
                v = f"{s(r.mean_diff)} [{s(r.ci_low)}, {s(r.ci_high)}]"
                row.append(f"**{v}**" if (r.p_holm < 0.05 and r.mean_diff > 0) else v)
        L.append("| " + " | ".join(row) + " |")
open(f"{V5}/T7.md", "w").write("\n".join(L) + "\n")

L = ["| Task | *n* | Logistic regression | k-nearest neighbours | Random forest |", "|---|---|---|---|---|"]
for t, name in TASKS:
    for i, n in enumerate(NB):
        row = [name if i == 0 else "", str(n)]
        for c in ["lr", "knn", "rf"]:
            row.append(cell(C4[(C4.task == t) & (C4.clf == c) & (C4.contrast == "F4 - strongest") & (C4.n == n)].iloc[0]))
        L.append("| " + " | ".join(row) + " |")
open(f"{V5}/S9.md", "w").write("\n".join(L) + "\n")
