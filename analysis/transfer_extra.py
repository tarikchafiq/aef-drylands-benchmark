"""Leave-one-aridity-zone-out transfer for F6_MULTI and F4_PCA20 (PCA fitted on the source
zones only), same draws as transfer_probe.transfer (seed 7, rng [seed, rep, target index]).
Usage: python transfer_extra.py ../data/analysis_table_v2_f6.csv ../results/final_v3/transfer_extra_runs.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from common import AEF, make_classifier, add_blocks, sample_per_class
from learning_curves_extra import F6, PCS

def run(src, dst, budgets=(5, 20, 50), n_reps=20, classifiers=("lr", "knn"), seed=7):
    df = add_blocks(pd.read_csv(src)); rows = []
    for task, gt in df.groupby("task"):
        sites = sorted(gt["site"].unique())
        for target in sites:
            source, test = gt[gt["site"] != target], gt[gt["site"] == target]
            pca = PCA(n_components=20, random_state=0).fit(source[AEF].to_numpy())
            ps = pd.DataFrame(pca.transform(source[AEF].to_numpy()), index=source.index, columns=PCS)
            pt = pca.transform(test[AEF].to_numpy())
            for rep in range(n_reps):
                rng = np.random.default_rng([seed, rep, sites.index(target)])
                for n in budgets:
                    tr = sample_per_class(source, n, rng)
                    if tr is None:
                        continue
                    for fs in ("F6_MULTI", "F4_PCA20"):
                        Xtr = tr[F6].to_numpy() if fs == "F6_MULTI" else ps.loc[tr.index].to_numpy()
                        Xte = test[F6].to_numpy() if fs == "F6_MULTI" else pt
                        for c in classifiers:
                            m = make_classifier(c, n, seed + rep).fit(Xtr, tr["class_id"].to_numpy())
                            rows.append(dict(task=task, target_site=target, rep=rep, n=n, featureset=fs, clf=c,
                                             bal_acc=balanced_accuracy_score(test["class_id"], m.predict(Xte))))
    pd.DataFrame(rows).to_csv(dst, index=False)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
