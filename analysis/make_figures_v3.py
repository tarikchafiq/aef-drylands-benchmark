"""Figures generated only from the result CSV files (results/final).

Usage: python make_figures.py ../results/final ../figures/final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"F1_IDX-ANN": "#999999", "F2_IDX-TS": "#E69F00", "F3_S2-FULL": "#56B4E9",
       "F6_MULTI": "#CC79A7", "F4_AEF": "#0072B2", "F4_PCA20": "#0072B2", "F5_AEF+IDX": "#009E73"}
LS = {"F4_PCA20": "--"}
LAB = {"F1_IDX-ANN": "F1 Indices, annual median (5)", "F2_IDX-TS": "F2 Index temporal stats (20)",
       "F3_S2-FULL": "F3 S2 bands + index stats (30)", "F4_AEF": "F4 AlphaEarth embedding (64)",
       "F5_AEF+IDX": "F5 AlphaEarth + index stats (84)", "F6_MULTI": "F6 S2 seasonal + S1 + terrain (66)",
       "F4_PCA20": "F4 AlphaEarth, 20 PCs (20)"}
TASK = {"lc4": "(a) Four classes", "bare": "(b) Barren vs vegetated", "lc5": "(c) Five classes (+ built-up)"}
ZONE = {"hyperarid": "Hyperarid", "arid": "Arid", "semiarid_dry_subhumid": "Semi-arid +\ndry sub-humid"}
CLF = {"lr": "logistic regression", "knn": "k-nearest neighbours", "rf": "random forest"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def _xaxis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.set_xlabel("Labelled samples per class")


def fig_learning_curves(res, out, clf):
    c = pd.read_csv(res / "table_learning_curves.csv")
    c = c[c["clf"] == clf]
    ns = sorted(c["n"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    for ax, t in zip(axes, TASK):
        for fs in COL:
            g = c[(c["task"] == t) & (c["featureset"] == fs)].sort_values("n")
            if g.empty:
                continue
            ax.plot(g["n"], g["mean"], LS.get(fs, "-"), marker="o", ms=2.5, lw=1.2, color=COL[fs], label=LAB[fs])
        _xaxis(ax, ns)
        ax.set_title(TASK[t], fontsize=8.5, loc="left")
    axes[0].set_ylabel("Balanced accuracy\n(spatial-block CV)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out / f"fig2_learning_curves_{clf}.png", dpi=300)
    plt.close(fig)


def fig_contrasts(res, out):
    k = pd.read_csv(res / "table_paired_contrasts.csv")
    ns = sorted(k["n"].unique())
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.2), sharex=True)
    for i, clf in enumerate(CLF):
        for j, t in enumerate(TASK):
            ax = axes[i, j]
            for a_, base, lab in [("F4_AEF", "F2_IDX-TS", "F4 − F2"), ("F4_AEF", "F3_S2-FULL", "F4 − F3"),
                                  ("F4_AEF", "F6_MULTI", "F4 − F6"), ("F4_PCA20", "F3_S2-FULL", "F4 (20 PCs) − F3")]:
                g = k[(k["clf"] == clf) & (k["task"] == t) & (k["contrast"] == f"{a_} - {base}")].sort_values("n")
                ls = "--" if a_ == "F4_PCA20" else "-"
                col = "#555555" if a_ == "F4_PCA20" else COL[base]
                ax.plot(g["n"], g["mean_diff"], ls, marker="o", ms=2.5, lw=1.1, color=col, label=lab)
                ax.fill_between(g["n"], g["ci_low"], g["ci_high"], color=col, alpha=.10, lw=0) if a_ == "F4_AEF" and base == "F6_MULTI" else None
                s = g[g["p_holm"] < 0.05]
                ax.scatter(s["n"], s["mean_diff"], s=30, facecolors="none", edgecolors=col, lw=1)
            ax.axhline(0, color="k", lw=.6)
            _xaxis(ax, ns)
            if i < 2:
                ax.set_xlabel("")
            if i == 0:
                ax.set_title(TASK[t], fontsize=8.5, loc="left")
            if j == 0:
                ax.set_ylabel(f"Δ balanced accuracy\n{CLF[clf]}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig3_paired_contrasts.png", dpi=300)
    plt.close(fig)


def fig_zone_transfer(res, out, n=20):
    z = pd.read_csv(res / "table_gap_by_zone.csv")
    z = z[(z["n"] == n) & (z["clf"] == "lr")]
    t = pd.read_csv(res / "table_transfer_lr_n20.csv")
    zones = list(ZONE)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    w = 0.38
    for ax, task in zip(axes, TASK):
        a = [z[(z["task"] == task) & (z["site"] == s)]["gap"].mean() for s in zones]
        e = [z[(z["task"] == task) & (z["site"] == s)]["gap_sd"].mean() for s in zones]
        b = [t[(t["task"] == task) & (t["target_site"] == s)]["F4-best"].mean() for s in zones]
        c = [t[(t["task"] == task) & (t["target_site"] == s)]["F6-best"].mean() for s in zones]
        x = np.arange(len(zones)); w = 0.27
        ax.bar(x - w, a, w, yerr=e, color="#0072B2", error_kw=dict(lw=.7, capsize=2), label="F4 within zones (spatial-block CV)")
        ax.bar(x, b, w, color="#D55E00", label="F4, zone held out")
        ax.bar(x + w, c, w, color="#CC79A7", label="F6 multi-sensor, zone held out")
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(x)
        ax.set_xticklabels([ZONE[s] for s in zones], fontsize=7.5)
        ax.set_title(TASK[task], fontsize=8.5, loc="left")
    axes[0].set_ylabel(f"Difference with best index set\n(balanced accuracy, n = {n}/class, LR)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig4_zone_and_transfer.png", dpi=300)
    plt.close(fig)


def fig_per_class(res, out):
    p = pd.read_csv(res / "table_per_class_n20.csv")
    names = {0: "Barren", 1: "Herbaceous", 2: "Shrub", 3: "Trees", 4: "Built-up"}
    fss = ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF", "F5_AEF+IDX"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x = np.arange(5)
    w = 0.16
    for i, fs in enumerate(fss):
        v = [p[(p["class_id"] == c) & (p["featureset"] == fs)]["f1"].mean() for c in range(5)]
        ax.bar(x + (i - 2) * w, v, w, color=COL[fs], label=LAB[fs].split(" (")[0])
    ax.set_xticks(x)
    ax.set_xticklabels([names[c] for c in range(5)])
    ax.set_ylabel("F1 score (n = 20/class, LR)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(out / "fig5_per_class_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for clf in CLF:
        fig_learning_curves(res, out, clf)
    fig_contrasts(res, out)
    fig_zone_transfer(res, out)
    fig_per_class(res, out)
