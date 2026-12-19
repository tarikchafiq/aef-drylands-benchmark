"""Markdown tables of manuscript v6 from results/v6 (refit-based inference) and results/v5/v4."""
import pandas as pd

V6 = "../results/v6"
K = pd.read_csv(f"{V6}/table_contrasts_refit.csv"); E = pd.read_csv(f"{V6}/table_contrasts_extra.csv")
ALL = pd.concat([K, E], ignore_index=True)
TASKS = [("lc4", "Four classes"), ("bare", "Barren vs vegetated"), ("lc5", "Five classes")]; NB = [2, 5, 10, 20, 50]
CL = {"lr": "LR", "knn": "kNN"}
fp = lambda p: "*p* < 0.005" if p < 0.005 else f"*p* = {p:.3f}"
s = lambda x: f"{x:+.3f}".replace("-", "−")
sig = lambda r: r.p_holm < 0.05 and r.mean_diff > 0


def get(t, c, lab, n):
    return ALL[(ALL.task == t) & (ALL.clf == c) & (ALL.contrast == lab) & (ALL.n == n)].iloc[0]


# Table 6
L = ["| Task | *n* | Logistic regression | k-nearest neighbours |", "|---|---|---|---|"]
for t, name in TASKS:
    for i, n in enumerate(NB):
        row = [name if i == 0 else "", str(n)]
        for c in ["lr", "knn"]:
            r = get(t, c, "F4 - strongest", n)
            v = f"{s(r.mean_diff)} [{s(r.ci_low)}, {s(r.ci_high)}], {fp(r.p_holm)}, {int(r.assign_pos)}/10"
            row.append(f"**{v}**" if sig(r) else v)
        L.append("| " + " | ".join(row) + " |")
open(f"{V6}/T6.md", "w").write("\n".join(L) + "\n")

# Table 7: means, bold = significant and positive
COLS7 = [("F4 - F6", "F4 − F6"), ("F4 - F6_CTX", "F4 − F6+CTX"), ("F4 - F6_TEX", "F4 − F6+TEX"), ("F4 - F6_L1C", "F4 − F6-L1C"),
         ("F4 - F3_L1C", "F4 − F3-L1C"), ("PCA20 - F3", "PCA20 − F3")]
L = ["| Task | *n* | Classifier | " + " | ".join(h for _, h in COLS7) + " |", "|---|---|---|" + "---|" * len(COLS7)]
for t, name in TASKS:
    first = True
    for n in [5, 20, 50]:
        for c in ["lr", "knn"]:
            row = [name if first else "", str(n) if c == "lr" else "", CL[c]]; first = False
            for lab, _ in COLS7:
                r = get(t, c, lab, n); v = s(r.mean_diff)
                row.append(f"**{v}**" if sig(r) else v)
            L.append("| " + " | ".join(row) + " |")
open(f"{V6}/T7.md", "w").write("\n".join(L) + "\n")

# S13: every contrast with its interval
L = ["| Task | Contrast | Classifier | *n* = 2 | *n* = 5 | *n* = 10 | *n* = 20 | *n* = 50 |", "|---|---|---|---|---|---|---|---|"]
for t, name in TASKS:
    for lab, h in [("F4 - strongest", "F4 − strongest index set")] + COLS7 + [("F6 - F3", "F6 − F3"), ("F6_TEX - F6", "F6+TEX − F6"),
                                                                            ("F3_L1C - F3", "F3-L1C − F3"), ("F6_L1C - F6", "F6-L1C − F6")]:
        for c in ["lr", "knn"]:
            row = [name, h, CL[c]]
            for n in NB:
                r = get(t, c, lab, n); v = f"{s(r.mean_diff)} [{s(r.ci_low)}, {s(r.ci_high)}]"
                row.append(f"**{v}**" if sig(r) else v)
            L.append("| " + " | ".join(row) + " |")
open(f"{V6}/S13.md", "w").write("\n".join(L) + "\n")

# S11: four-class task on the shared assignment
c = pd.read_csv(f"{V6}/table_lc4_shared_contrast.csv")
L = ["| Classifier | *n* | Original assignment (v5) | Shared assignment | Change |", "|---|---|---|---|---|"]
for _, r in c.iterrows():
    L.append(f"| {CL[r['clf']]} | {int(r['n'])} | {s(r['bal_acc'])} | {s(r['shared'])} | {s(r['shared'] - r['bal_acc'])} |")
open(f"{V6}/S11.md", "w").write("\n".join(L) + "\n")

# S12: composition-matched transfer
m = pd.read_csv(f"{V6}/table_matched_transfer_n20.csv")
ZN = {"hyperarid": "Hyperarid", "arid": "Arid", "semiarid_dry_subhumid": "Semi-arid + dry sub-humid"}
lab = {"F1_IDX-ANN": "F1", "F2_IDX-TS": "F2", "F3_S2-FULL": "F3"}
L = ["| Task | Zone | Classifier | Baseline | Zone in training (CV) | Sector held out | Zone held out | Sector − zone |", "|---|---|---|---|---|---|---|---|"]
for t, name in TASKS:
    for z in ["hyperarid", "arid", "semiarid_dry_subhumid"]:
        for c in ["lr", "knn"]:
            g = m[(m.task == t) & (m.zone == z) & (m.clf == c)].set_index("condition")
            cell = lambda k: f"{s(g.loc[k, 'gain'])} [{s(g.loc[k, 'ci_low'])}, {s(g.loc[k, 'ci_high'])}]"
            row = [name, ZN[z], CL[c], lab[g.iloc[0].baseline]] + [cell(k) for k in ["cv", "sector", "zone", "sector - zone"]]
            L.append("| " + " | ".join(row) + " |")
open(f"{V6}/S12.md", "w").write("\n".join(L) + "\n")
print("ok")
