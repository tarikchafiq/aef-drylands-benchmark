"""Fig. 1 without political boundaries: removes the 1-px LSIB border lines (RGB 85,85,85) burnt into
the Earth Engine thumbnail (figures/final/map_raw.png) by majority filling from neighbouring pixels,
then adds axes and legend. Extent: plate carree, lon -18..40, lat 10..(10 + 58*h/w)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image
from collections import Counter

im = np.array(Image.open("../figures/final/map_raw.png").convert("RGBA"))
h, w, _ = im.shape
border = (im[..., 0] == 85) & (im[..., 1] == 85) & (im[..., 2] == 85) & (im[..., 3] > 0)
out = im.copy()
ys, xs = np.nonzero(border)
for r in (2, 3, 5):
    left = []
    for y, x in zip(ys, xs):
        win = out[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 4)
        cand = [tuple(p) for p in win if not (p[0] == 85 and p[1] == 85 and p[2] == 85 and p[3] > 0)
                and not (p[0] == 26 and p[1] == 26 and p[2] == 26)]
        if cand:
            out[y, x] = Counter(cand).most_common(1)[0][0]
        else:
            left.append((y, x))
    if not left:
        break
    ys, xs = map(np.array, zip(*left))
print("border pixels:", int(border.sum()), "left unfilled:", 0 if not len(ys) or not left else len(left))
top = 10 + 58 * h / w
fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.imshow(out, extent=(-18, 40, 10, top), interpolation="nearest")
ax.set_xlim(-18, 40); ax.set_ylim(10, top)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
leg = [Patch(fc="#f3e3b3", label="Hyperarid (AI < 0.03)"), Patch(fc="#e0b36a", label="Arid (0.03–0.2)"),
       Patch(fc="#a7c47a", label="Semi-arid + dry sub-humid (0.2–0.65)"), Patch(fc="#d9d9d9", label="Not dryland (AI ≥ 0.65)"),
       Patch(fc="white", ec="0.6", lw=0.6, label="No aridity data"),
       Line2D([], [], ls="", marker="o", ms=3, color="#1a1a1a", label="GLanCE reference unit (n = 2,819)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig("../figures/final_v3/fig1_study_area.png", dpi=300)
