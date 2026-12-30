"""Figures 3, 4 and 5 of the ISPRS version (learning curves, labels saved, eight-class per-class F1).
Inputs: refit-based mean curves (results/v6, results/lc8, results/confirm) and results/table_label_equivalence.csv."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
NB = [2, 5, 10, 20, 50]
STY = {"F2_IDX-TS": ("F2 index statistics", "#CC79A7", "-", "s"), "F3_S2-FULL": ("F3 spectral set", "#E69F00", "-", "^"),
       "F6_MULTI": ("F6 multi-sensor", "#777777", "-", "D"), "F6_L1C": ("F6-L1C", "#333333", "--", "D"),
       "F4_AEF": ("F4 embeddings", "#0072B2", "-", "o")}
CHANCE = {"bare": 0.5, "lc4": 0.25, "lc5": 0.2, "lc8": 0.125}
TITLE = {"bare": "Barren vs vegetated", "lc4": "Four classes", "lc5": "Five classes", "lc8": "Eight classes (exploratory)"}


def curves(clf="lr"):
    import sys; sys.path.insert(0, str(Path(__file__).parent))
    from label_equivalence import curves as C
    c = C(); return c[(c.region == "north") & (c.clf == clf)]


def fig3(out, clf="lr"):
    c = curves(clf)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True)
    for ax, t, L in zip(axs, ["bare", "lc4", "lc5", "lc8"], "abcd"):
        g = c[c.task == t]
        for fs, (lab, col, ls, mk) in STY.items():
            d = g[g.featureset == fs].sort_values("n")
            if len(d) == 0: continue
            ax.plot(d.n, d.bal_acc, ls=ls, color=col, marker=mk, ms=3.2, lw=1.8 if fs == "F4_AEF" else 1.0, label=lab, zorder=3 if fs == "F4_AEF" else 2)
        ax.axhline(CHANCE[t], color="0.6", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_xticks(NB); ax.set_xticklabels([str(n) for n in NB]); ax.minorticks_off()
        ax.set_title(TITLE[t], fontsize=8, loc="left"); ax.margins(y=0.06)
        ax.text(-0.2, 1.06, L, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axs[0].set_ylabel("Balanced accuracy"); fig.supxlabel("Labels per class", fontsize=8, y=0.13)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.31, wspace=0.32)
    fig.savefig(out, dpi=300); return fig


def fig4(out, clf="lr"):
    T = pd.read_csv(R / "table_label_equivalence.csv"); T = T[T.clf == clf]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    series = [("north", "lc4", "Four classes, N. Africa", "#009E73", "o"), ("north", "lc5", "Five classes, N. Africa", "#0072B2", "s"),
              ("north", "lc8", "Eight classes, N. Africa", "#D55E00", "^"), ("south", "lc4", "Four classes, S. Africa", "#009E73", "o"),
              ("north", "bare", "Barren vs vegetated, N. Africa", "#999999", "D")]
    TOP = 90
    for ax, base, L, ttl in zip(axs, ["strongest", "F6_L1C"], "ab", ["Strongest index-based set (F2 or F3)", "Level-1C multi-sensor stack (F6-L1C)"]):
        ax.axhspan(55, 130, color="0.93", zorder=0); ax.text(2.05, 70, "not reached\nwithin 50", fontsize=7, va="center", color="0.35")
        ax.plot([2, 20], [2, 20], ls="--", color="0.5", lw=0.8)
        for reg, t, lab, col, mk in series:
            if base == "F6_L1C" and t == "lc8": continue
            d = T[(T.region == reg) & (T.task == t) & (T.baseline == base)].sort_values("n_aef")
            if len(d) == 0: continue
            y = np.where(d.flag == ">", TOP, d.n_baseline.clip(lower=2))
            off = {"lc4": 0.96, "lc5": 1.0, "lc8": 1.04, "bare": 1.0}[t] * (1.03 if reg == "south" else 1)
            ax.plot(d.n_aef * off, y, marker=mk, ms=4, color=col, mfc="white" if reg == "south" else col, lw=0.9, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"])
        ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels(["2", "5", "10", "20", "50"]); ax.minorticks_off()
        ax.set_ylim(1.7, 130); ax.set_xlim(1.8, 23); ax.set_title(ttl, fontsize=8, loc="left")
        ax.set_xlabel("Labels per class for the embeddings")
        ax.text(-0.12, 1.05, L, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axs[0].set_ylabel("Labels per class the baseline\nneeds for the same accuracy")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.9, bottom=0.33, wspace=0.08)
    fig.savefig(out, dpi=300); return fig


def fig5(out):
    P = pd.read_csv(R / "lc8/north/table_lc8_perclass_n20.csv")
    order = ["soil", "rock", "sand", "trees", "shrub", "grassland", "agriculture", "developed"]
    fss = ["F2_IDX-TS", "F3_S2-FULL", "F6_MULTI", "F4_AEF"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6)); w = 0.2
    for i, fs in enumerate(fss):
        d = P[P.featureset == fs].set_index("cls").loc[order]
        lab, col, _, _ = STY[fs]
        ax.bar(np.arange(8) + (i - 1.5) * w, d.f1, width=w, color=col, label=lab, edgecolor="white", lw=0.3)
    ax.set_xticks(range(8)); ax.set_xticklabels([o.capitalize() for o in order], rotation=40, ha="right")
    ax.set_ylabel("F1 score"); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.18))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.84, bottom=0.27)
    fig.savefig(out, dpi=300); return fig
