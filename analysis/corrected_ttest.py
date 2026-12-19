"""Corrected resampled t-test (Nadeau and Bengio, 2003; Bouckaert and Frank, 2004) for repeated k-fold CV.

Training sets of different folds and repetitions overlap, so the fold x repetition scores are not independent.
The test inflates the variance by (1/J + n_test/n_train), J = folds x repetitions, n_test/n_train = 1/(k-1).
Unit of analysis: one fold x repetition (J = 100), score = mean balanced accuracy over the aridity zones of the
test fold. Holm correction across budgets within each task x classifier x contrast.
Usage: python corrected_ttest.py RUNS.csv [RUNS2.csv ...] --h1 table_h1_h2.csv --out results/final_v3
"""
import argparse
import numpy as np, pandas as pd
from scipy import stats


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj


def corrected_t(d, k=5):
    J = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1 / J + 1 / (k - 1)) * v)
    t = m / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--h1"); ap.add_argument("--out")
    a = ap.parse_args()
    r = pd.concat([pd.read_csv(f) for f in a.runs])
    r = r[~r["featureset"].isin(["F4_check"])]
    fold = r.groupby(["task", "clf", "n", "featureset", "fold", "rep"])["bal_acc"].mean().unstack("featureset")
    h1 = pd.read_csv(a.h1)
    out = []
    for (task, clf), g in fold.groupby(level=[0, 1]):
        for label in ["F4_AEF - strongest", "F4_AEF - F6_MULTI", "F4_PCA20 - F3_S2-FULL"]:
            res = []
            for n, gn in g.groupby(level=2):
                if label == "F4_AEF - strongest":
                    base = h1[(h1.task == task) & (h1.clf == clf) & (h1.n == n)].strongest.iloc[0]
                    d = (gn["F4_AEF"] - gn[base]).dropna().to_numpy()
                else:
                    x, y = label.split(" - "); d = (gn[x] - gn[y]).dropna().to_numpy()
                res.append((n, *corrected_t(d)))
            ph = holm([x[4] for x in res])
            for (n, m, lo, hi, p), q in zip(res, ph):
                out.append(dict(task=task, clf=clf, contrast=label, n=n, mean_diff=m, ci_low=lo, ci_high=hi, p=p, p_holm=q))
    o = pd.DataFrame(out); o.to_csv(f"{a.out}/table_corrected_ttest.csv", index=False)
    sig = o.assign(s=(o.p_holm < 0.05) & (o.mean_diff > 0), neg=(o.p_holm < 0.05) & (o.mean_diff < 0))
    print(sig.pivot_table(index=["contrast", "task", "n"], columns="clf", values="s", aggfunc="sum").to_string())
    print(sig[sig.neg][["contrast", "task", "clf", "n", "mean_diff", "p_holm"]].round(3).to_string())
