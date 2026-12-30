"""Table 4 of the ISPRS version: embeddings minus strongest index-based set and minus Level-1C multi-sensor stack,
North Africa and the Sahel, ten assignments (refit-based). Eight-class rows: exploratory task, minus F6 (Level-2A),
because Level-1C features were not part of the eight-class runs."""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
a = pd.read_csv(R / "v6/table_contrasts_refit.csv"); a = a[a.contrast == "F4 - strongest"]
x = pd.read_csv(R / "v6/table_contrasts_extra.csv"); x = x[x.contrast == "F4 - F6_L1C"]
p8 = R / "lc8/north/table_lc8_contrasts.csv"
l8 = pd.read_csv(p8) if p8.exists() else None
fmt = lambda r: ("**" if (r.p_holm < 0.05 and r.mean_diff > 0) else "") + f"{r.mean_diff:+.3f}" + ("**" if (r.p_holm < 0.05 and r.mean_diff > 0) else "")
lines = ["| Task | *n* | Index-based, LR | Index-based, kNN | Level-1C stack, LR | Level-1C stack, kNN |",
         "|-------------------|------|-----------------|-----------------|-----------------|-----------------|"]
names = {"bare": "Barren vs vegetated", "lc4": "Four classes", "lc5": "Five classes"}
for t in ["bare", "lc4", "lc5"]:
    for i, n in enumerate([5, 10, 20, 50]):
        g = lambda d, c: fmt(d[(d.task == t) & (d.clf == c) & (d.n == n)].iloc[0])
        lines.append(f"| {names[t] if i == 0 else ''} | {n} | {g(a,'lr')} | {g(a,'knn')} | {g(x,'lr')} | {g(x,'knn')} |")
if l8 is not None:
    s, f6 = l8[l8.contrast == "F4 - strongest"], l8[l8.contrast == "F4 - F6"]
    for i, n in enumerate([n for n in [5, 10, 20, 50] if n in set(l8.n)]):
        g = lambda d, c: fmt(d[(d.clf == c) & (d.n == n)].iloc[0])
        lines.append(f"| {'Eight classes (exploratory)ᵃ' if i == 0 else ''} | {n} | {g(s,'lr')} | {g(s,'knn')} | {g(f6,'lr')} | {g(f6,'knn')} |")
open(R / "table4_isprs.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
