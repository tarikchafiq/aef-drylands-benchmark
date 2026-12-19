"""v4 summary tables.
Pooled balanced accuracy = computed on the whole test fold (all aridity zones, all classes present).
Inference on pooled scores: corrected resampled t-test over the 100 fold x repetition scores (Nadeau and Bengio, 2003),
Holm across budgets. Random forest (not re-run pooled): fold score = mean of the zone scores.
Also: number of aridity-zone x fold units with a positive difference (pre-registered unit of analysis)."""
import glob
import numpy as np, pandas as pd
from corrected_ttest import corrected_t, holm

R = "../results/v7r4"
m = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/learning_curves_runs_main_*.csv")])
pooled = m[(m.site == "ALL") & (m.clf != "rf")]
v3 = pd.read_csv("../results/v7r3/learning_curves_runs.csv")
rf = v3[v3.clf == "rf"].groupby(["task", "clf", "n", "featureset", "fold", "rep"])["bal_acc"].mean().reset_index()
fold = pd.concat([pooled[["task", "clf", "n", "featureset", "fold", "rep", "bal_acc"]], rf])
F = fold.set_index(["task", "clf", "n", "fold", "rep", "featureset"])["bal_acc"].unstack()

means = F.groupby(level=[0, 1, 2]).mean()
means.round(4).to_csv(f"{R}/table_pooled_means.csv")
sds = F.groupby(level=[0, 1, 2]).std()
sds.round(4).to_csv(f"{R}/table_pooled_sd.csv")

units = v3.groupby(["task", "clf", "n", "site", "fold", "featureset"])["bal_acc"].mean().unstack()
out = []
for (task, clf), g in F.groupby(level=[0, 1]):
    for label in ["F4 - strongest", "F4 - F6", "PCA20 - F3", "F6 - F3", "F5 - F4"]:
        res = []
        for n, gn in g.groupby(level=2):
            mm = means.loc[(task, clf, n)]
            strongest = "F2_IDX-TS" if mm["F2_IDX-TS"] >= mm["F3_S2-FULL"] else "F3_S2-FULL"
            a, b = {"F4 - strongest": ("F4_AEF", strongest), "F4 - F6": ("F4_AEF", "F6_MULTI"),
                    "PCA20 - F3": ("F4_PCA20", "F3_S2-FULL"), "F6 - F3": ("F6_MULTI", "F3_S2-FULL"),
                    "F5 - F4": ("F5_AEF+IDX", "F4_AEF")}[label]
            d = (gn[a] - gn[b]).dropna().to_numpy()
            u = units.loc[(task, clf, n)]
            du = (u[a] - u[b]).dropna()
            res.append((n, b, *corrected_t(d), int((du > 0).sum()), len(du)))
        ph = holm([x[5] for x in res])
        for (n, base, md, lo, hi, p, pos, tot), q in zip(res, ph):
            out.append(dict(task=task, clf=clf, contrast=label, n=n, baseline=base, mean_diff=md, ci_low=lo,
                            ci_high=hi, p=p, p_holm=q, units_positive=pos, units=tot))
o = pd.DataFrame(out)
o.to_csv(f"{R}/table_contrasts_v4.csv", index=False)
pd.set_option("display.width", 250)
for c in ["F4 - strongest", "F4 - F6", "PCA20 - F3"]:
    print(c)
    print(o[o.contrast == c].pivot_table(index=["task", "n"], columns="clf",
          values=["mean_diff", "p_holm", "units_positive"]).round(3).to_string())
print(means.xs("lr", level=1).round(3).to_string())
