"""Figures for manuscript v4 (all values read from results/v4 and results/final_v3)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

R4, R3, OUT = "../results/v4", "../results/final_v3", "../figures/final_v4"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
TASK = {"lc4": "(a) Four classes", "bare": "(b) Barren vs vegetated", "lc5": "(c) Five classes (+ built-up)"}
COL = {"F1_IDX-ANN": "#999999", "F2_IDX-TS": "#E69F00", "F3_S2-FULL": "#56B4E9", "F6_MULTI": "#CC79A7",
       "F4_AEF": "#0072B2", "F4_PCA20": "#0072B2", "F5_AEF+IDX": "#009E73"}
LAB = {"F1_IDX-ANN": "F1 annual index medians (5)", "F2_IDX-TS": "F2 index statistics (20)",
       "F3_S2-FULL": "F3 bands + index statistics (30)", "F6_MULTI": "F6 S2 seasonal + S1 + terrain (66)",
       "F4_AEF": "F4 AlphaEarth (64)", "F4_PCA20": "F4 AlphaEarth, 20 PCs (20)", "F5_AEF+IDX": "F5 AlphaEarth + index stats (84)"}
CHANCE = {"lc4": 0.25, "bare": 0.5, "lc5": 0.2}

means = pd.read_csv(f"{R4}/table_pooled_means.csv").set_index(["task", "clf", "n"])
sds = pd.read_csv(f"{R4}/table_pooled_sd.csv").set_index(["task", "clf", "n"])
for clf in ["lr", "knn"]:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    for ax, t in zip(axes, TASK):
        g = means.loc[(t, clf)]; s = sds.loc[(t, clf)]
        for fs in COL:
            ax.plot(g.index, g[fs], "--" if fs == "F4_PCA20" else "-", marker="o", ms=2.5, lw=1.2, color=COL[fs], label=LAB[fs])
        ax.fill_between(g.index, g["F4_AEF"] - s["F4_AEF"], g["F4_AEF"] + s["F4_AEF"], color=COL["F4_AEF"], alpha=.12, lw=0)
        ax.axhline(CHANCE[t], color="0.6", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"])
        ax.set_title(TASK[t], fontsize=8); ax.set_xlabel("Labels per class")
    axes[0].set_ylabel("Balanced accuracy (whole test fold)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig(f"{OUT}/fig2_learning_curves_{clf}.png", dpi=300); plt.close(fig)

k = pd.read_csv(f"{R4}/table_contrasts_v4.csv")
CC = {"F4 - strongest": ("#E69F00", "-", "F4 − strongest index set"), "F4 - F6": ("#CC79A7", "-", "F4 − F6"),
      "PCA20 - F3": ("#555555", "--", "F4 (20 PCs) − F3")}
fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.2), sharex=True)
for i, clf in enumerate(["lr", "knn", "rf"]):
    for j, t in enumerate(TASK):
        ax = axes[i, j]
        for c, (col, ls, lab) in CC.items():
            g = k[(k.clf == clf) & (k.task == t) & (k.contrast == c)].sort_values("n")
            ax.plot(g.n, g.mean_diff, ls, marker="o", ms=2.5, lw=1.1, color=col, label=lab)
            if c == "F4 - strongest":
                ax.fill_between(g.n, g.ci_low, g.ci_high, color=col, alpha=.15, lw=0)
            s = g[g.p_holm < 0.05]
            ax.scatter(s.n, s.mean_diff, s=30, facecolors="none", edgecolors=col, lw=1)
        ax.axhline(0, color="0.5", lw=0.6); ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"])
        if i == 0: ax.set_title(TASK[t], fontsize=8)
        if j == 0: ax.set_ylabel({"lr": "Logistic regression", "knn": "k-nearest neighbours", "rf": "Random forest"}[clf] + "\nDifference in BA")
        if i == 2: ax.set_xlabel("Labels per class")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/fig3_paired_contrasts.png", dpi=300); plt.close(fig)

p = pd.read_csv(f"{R4}/per_class_f1_ci.csv"); p = p[p.task == "lc5"]
names = ["Barren", "Herbaceous", "Shrub", "Trees", "Built-up"]
fss = ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"]
fig, ax = plt.subplots(figsize=(5.2, 2.9)); x = np.arange(5); w = 0.2
for i, fs in enumerate(fss):
    g = p[p.featureset == fs].sort_values("class_id")
    ax.bar(x + (i - 1.5) * w, g.f1, w, yerr=[g.f1 - g.ci_low, g.ci_high - g.f1], color=COL[fs], label=LAB[fs],
           error_kw=dict(lw=.6, capsize=1.5))
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("F1 score"); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.savefig(f"{OUT}/fig4_per_class_f1.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Fig 5: transfer, aridity zones vs longitude sectors (four classes and five classes, LR, n = 20)
tz = pd.read_csv(f"{R3}/table_transfer_lr_n20.csv")
sec = pd.read_csv(f"{R4}/runs_sector.csv"); sec = sec[(sec.clf == "lr") & (sec.n == 20)]
sg = sec.groupby(["task", "sector", "featureset"]).bal_acc.mean().unstack()
sg["best"] = sg[["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]].max(axis=1)
zone_gap = pd.read_csv(f"{R3}/table_gap_by_zone.csv"); zone_gap = zone_gap[(zone_gap.n == 20) & (zone_gap.clf == "lr")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="row")
ZN = {"hyperarid": "Hyperarid", "arid": "Arid", "semiarid_dry_subhumid": "Semi-arid +\ndry sub-humid"}
for r, t in enumerate(["lc4", "lc5"]):
    ax = axes[r, 0]; zs = list(ZN); xx = np.arange(3); w = 0.27
    a = [zone_gap[(zone_gap.task == t) & (zone_gap.site == z)].gap.mean() for z in zs]
    b = [tz[(tz.task == t) & (tz.target_site == z)]["F4-best"].mean() for z in zs]
    c = [tz[(tz.task == t) & (tz.target_site == z)]["F6-best"].mean() for z in zs]
    ax.bar(xx - w, a, w, color="#0072B2", label="F4, zone seen in training (spatial-block CV)")
    ax.bar(xx, b, w, color="#D55E00", label="F4, zone held out")
    ax.bar(xx + w, c, w, color="#CC79A7", label="F6, zone or sector held out")
    ax.set_xticks(xx); ax.set_xticklabels([ZN[z] for z in zs]); ax.axhline(0, color="0.5", lw=.6)
    ax.set_ylabel(("Four classes" if t == "lc4" else "Five classes") + "\nDifference with best index set")
    if r == 0: ax.set_title("(a) Aridity zone held out", fontsize=8)
    ax = axes[r, 1]; ss = ["west", "centre", "east"]
    ax.bar(np.arange(3) - w / 2, [sg.loc[(t, s), "F4_AEF"] - sg.loc[(t, s), "best"] for s in ss], w, color="#D55E00")
    ax.bar(np.arange(3) + w / 2, [sg.loc[(t, s), "F6_MULTI"] - sg.loc[(t, s), "best"] for s in ss], w, color="#CC79A7")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(["West (< 0° E)", "Centre (0–20° E)", "East (≥ 20° E)"])
    ax.axhline(0, color="0.5", lw=.6)
    if r == 0: ax.set_title("(b) Longitude sector held out", fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.3, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{OUT}/fig5_transfer.png", dpi=300); plt.close(fig)

# Fig 6: buffer sensitivity (LR, n = 20, mean over aridity-zone units)
b = pd.read_csv(f"{R4}/runs_buffer.csv"); b = b[(b.clf == "lr") & (b.n == 20)]
v3 = pd.read_csv(f"{R3}/learning_curves_runs.csv"); v3 = v3[(v3.clf == "lr") & (v3.n == 20)].assign(buffer_km=0.0)
bb = pd.concat([v3, b])
g = bb.groupby(["task", "buffer_km", "fold", "rep", "featureset"]).bal_acc.mean().unstack()
mm = g.groupby(level=[0, 1]).mean()
bestset = mm[["F1_IDX-ANN", "F2_IDX-TS", "F3_S2-FULL"]].idxmax(axis=1)
g["best"] = [g.loc[i, bestset.loc[i[:2]]] for i in g.index]
g["d4"] = g["F4_AEF"] - g["best"]; g["d6"] = g["F4_AEF"] - g["F6_MULTI"]
s = g.groupby(level=[0, 1])[["d4", "d6"]].agg(["mean", "std"])
s.round(4).to_csv(f"{R4}/table_buffer_lr_n20.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, t in zip(axes, TASK):
    q = s.loc[t]; xb = q.index.to_numpy()
    ax.errorbar(xb - 2, q[("d4", "mean")], yerr=q[("d4", "std")], marker="o", ms=3, lw=1.1, capsize=2, color="#E69F00", label="F4 − best index set")
    ax.errorbar(xb + 2, q[("d6", "mean")], yerr=q[("d6", "std")], marker="s", ms=3, lw=1.1, capsize=2, color="#CC79A7", label="F4 − F6")
    ax.axhline(0, color="0.5", lw=.6); ax.set_xticks([0, 25, 50, 100]); ax.set_title(TASK[t], fontsize=8)
axes[1].set_xlabel("Buffer between training and test units (km)")
axes[0].set_ylabel("Difference in balanced accuracy")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_buffer.png", dpi=300); plt.close(fig)
print(s.round(3).to_string())
