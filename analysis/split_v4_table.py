"""Recreate the two analysis tables used by the main runs from data/analysis_table_v4.csv
(same rows, same order; the extra v4 columns do not affect the draws)."""
import pandas as pd
v = pd.read_csv("../data/analysis_table_v4.csv")
v.to_csv("../data/analysis_table_v2_f6.csv", index=False)                      # lc4, lc5, bare
v[v["task"].isin(["lc5", "bare"])].to_csv("../data/analysis_table_f6.csv", index=False)  # lc5, bare
