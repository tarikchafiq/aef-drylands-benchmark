"""Fig. 1 with the replication region: (a) main study region (Earth Engine thumbnail, borders removed as in
make_fig1_noborders.py); (b) southern African replication region: Earth Engine thumbnail of the same aridity
classes (Global-AI v3, Zomer et al. 2022; script gee/10_fig1b_aridity_thumbnail.js). No political boundaries."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image
from collections import Counter

im = np.array(Image.open("../figures/final/map_raw.png").convert("RGBA")); h, w, _ = im.shape
border = (im[..., 0] == 85) & (im[..., 1] == 85) & (im[..., 2] == 85) & (im[..., 3] > 0)
out = im.copy(); ys, xs = np.nonzero(border)
for r in (2, 3, 5):
    left = []
    for y, x in zip(ys, xs):
        win = out[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 4)
        cand = [tuple(p) for p in win if not (p[0] == 85 and p[1] == 85 and p[2] == 85 and p[3] > 0) and not (p[0] == 26 and p[1] == 26 and p[2] == 26)]
        if cand: out[y, x] = Counter(cand).most_common(1)[0][0]
        else: left.append((y, x))
    if not left: break
    ys, xs = map(np.array, zip(*left))
top = 10 + 58 * h / w

C = {"hyper": "#f3e3b3", "arid": "#e0b36a", "semi": "#a7c47a"}
d = pd.read_csv("../data/confirm_southern_africa_2018.csv")
d["zone"] = np.where(d.ai < 0.03, "hyper", np.where(d.ai < 0.2, "arid", "semi"))
LON, LAT = (11, 41), (-35.5, -15)
imb = np.array(Image.open("../figures/final_v9/map_raw_southern_africa.png").convert("RGBA"))

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
fig = plt.figure(figsize=(7.2, 3.6))
axa = fig.add_axes([0.07, 0.30, 0.58, 0.64]); axb = fig.add_axes([0.72, 0.36, 0.26, 0.52])
axa.imshow(out, extent=(-18, 40, 10, top), interpolation="nearest"); axa.set_xlim(-18, 40); axa.set_ylim(10, top)
axa.set_xlabel("Longitude (°)"); axa.set_ylabel("Latitude (°)")
axa.set_title("a  Main study region", loc="left", fontsize=8, fontweight="bold")
axb.imshow(imb, extent=(LON[0], LON[1], LAT[0], LAT[1]), interpolation="nearest")
axb.scatter(d.lon, d.lat, s=1.2, c="#1a1a1a", linewidths=0, zorder=3)
axb.set_xlim(*LON); axb.set_ylim(*LAT); axb.set_aspect("equal")
axb.set_xlabel("Longitude (°)")
axb.set_title("b  Replication region", loc="left", fontsize=8, fontweight="bold")
for ax in (axa, axb):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
leg = [Patch(fc=C["hyper"], label="Hyperarid (AI < 0.03)"), Patch(fc=C["arid"], label="Arid (0.03–0.2)"),
       Patch(fc=C["semi"], label="Semi-arid + dry sub-humid (0.2–0.65)"), Patch(fc="#d9d9d9", label="Not dryland (AI ≥ 0.65)"),
       Patch(fc="white", ec="0.6", lw=0.6, label="No aridity data"),
       Line2D([], [], ls="", marker="o", ms=2.5, color="#1a1a1a", label="Reference unit (a: n = 2,819; b: n = 1,418)")]
fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.savefig("../figures/final_v9/fig1_study_area.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
print("ok", d.zone.value_counts().to_dict())
