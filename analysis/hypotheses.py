"""Apply the pre-specified decision rules (manuscript Section 3.8) to the result tables."""
import sys
import pandas as pd
res = sys.argv[1]
c = pd.read_csv(f"{res}/table_learning_curves.csv")
k = pd.read_csv(f"{res}/table_paired_contrasts.csv")
rows = []
for (task, clf, n), g in c.groupby(["task", "clf", "n"]):
    m = g.set_index("featureset")["mean"]
    base = "F2_IDX-TS" if m["F2_IDX-TS"] >= m["F3_S2-FULL"] else "F3_S2-FULL"
    kk = k[(k.task == task) & (k.clf == clf) & (k.n == n) & (k.contrast == f"F4_AEF - {base}")].iloc[0]
    rows.append(dict(task=task, clf=clf, n=n, strongest=base, diff=kk.mean_diff, p_holm=kk.p_holm,
                     aef_better=(kk.p_holm < 0.05) and (kk.mean_diff > 0),
                     aef_worse=(kk.p_holm < 0.05) and (kk.mean_diff < 0)))
h = pd.DataFrame(rows)
h.to_csv(f"{res}/table_h1_h2.csv", index=False)
print(h.round(3).to_string())
print()
for task, g in h.groupby("task"):
    per_n = g[g.n <= 20].groupby("n")["aef_better"].sum()
    h1 = (per_n >= 2).all()
    print(task, "H1 (>=2/3 classifiers significant at every n<=20):", h1, dict(per_n))
    print(task, "   budgets with >=2/3 classifiers significant:", list(per_n[per_n >= 2].index))
    at50 = g[g.n == 50]["aef_better"].sum()
    print(task, "   n=50 classifiers still significant:", at50)
