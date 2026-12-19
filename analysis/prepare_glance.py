"""Build the analysis table from the GLanCE + feature extraction (reference year 2018).

Tasks
  lc5  : GLanCE Level-1 classes barren(4), herbaceous(7), shrub(6), trees(5), developed(3)
  lc4  : lc5 without developed (vegetation-structure classes only)
  bare : barren (1) vs vegetated (0: trees, shrub, herbaceous)  -- degradation-relevant contrast
Water (L1 = 1, n = 22) is excluded.
'site' = aridity zone (Zomer et al. 2022 classes): hyperarid (<0.03), arid (0.03-0.2),
semi-arid + dry sub-humid (0.2-0.65). It is the reporting unit, not the CV grouping;
spatial blocks are global (see common.add_blocks with global_blocks=True).

Usage: python prepare_glance.py ../data/glance_features_2018.csv ../data/analysis_table.csv
"""
import sys
import pandas as pd

L1_NAMES = {3: "developed", 4: "barren", 5: "trees", 6: "shrub", 7: "herbaceous"}

def zone(ai):
    if ai < 0.03:
        return "hyperarid"
    if ai < 0.2:
        return "arid"
    return "semiarid_dry_subhumid"

def build(src):
    d = pd.read_csv(src)
    d = d[d["L1"].isin(L1_NAMES)].copy()
    d["site"] = d["ai"].apply(zone)
    lc5 = d.copy()
    lc5["task"] = "lc5"
    lc5["class_id"] = lc5["L1"].map({4: 0, 7: 1, 6: 2, 5: 3, 3: 4})
    lc4 = d[d["L1"].isin([4, 5, 6, 7])].copy()
    lc4["task"] = "lc4"
    lc4["class_id"] = lc4["L1"].map({4: 0, 7: 1, 6: 2, 5: 3})
    bare = d[d["L1"].isin([4, 5, 6, 7])].copy()
    bare["task"] = "bare"
    bare["class_id"] = (bare["L1"] == 4).astype(int)
    out = pd.concat([lc5, lc4, bare], ignore_index=True)
    out["point_id"] = out["Glance_ID"]
    return out

if __name__ == "__main__":
    t = build(sys.argv[1])
    t.to_csv(sys.argv[2], index=False)
    print(t.groupby(["task", "site", "class_id"]).size().unstack(fill_value=0))
