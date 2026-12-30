"""Model for the example maps (Fig. 6): logistic regression (C = 1, standardised features) on one draw of 20 units per class
(eight-class task, rng seed 2026), from North African and Sahelian units outside both map windows and a 0.3 degree margin.
The standardisation is folded into the weights so that the model can be applied in Earth Engine
(gee/11_fig_maps_eight_class.js). Output: results/lc8_map_model_folded.json"""
import json, numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import lc8_run as m
from common import F3, AEF, sample_per_class
W = {"draa": [-6.2, 30.0, -5.6, 30.5], "maradi": [6.9, 13.3, 7.5, 13.8]}
d, _ = m.build("north")
near = np.zeros(len(d), bool)
for (x0, y0, x1, y1) in W.values():
    near |= ((d.lon > x0 - 0.3) & (d.lon < x1 + 0.3) & (d.lat > y0 - 0.3) & (d.lat < y1 + 0.3)).to_numpy()
tr = sample_per_class(d[~near], 20, np.random.default_rng(2026)); out = {}
for name, cols in [("F3", F3), ("F4", AEF)]:
    X = tr[cols].to_numpy(); sc = StandardScaler().fit(X); lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X), tr.class_id)
    Wt = lr.coef_ / sc.scale_; b = lr.intercept_ - (lr.coef_ * sc.mean_ / sc.scale_).sum(1)
    assert (np.argmax(X @ Wt.T + b, 1) == lr.predict(sc.transform(X))).all()
    out[name] = dict(cols=cols, W=[[float("%.6g" % v) for v in r] for r in Wt], b=[float("%.6g" % v) for v in b])
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "lc8_map_model_folded.json", "w"), separators=(",", ":"))
