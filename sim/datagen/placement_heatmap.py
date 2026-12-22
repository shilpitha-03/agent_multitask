"""Top-down heatmap of the initial object positions in the 240 synthetic demos (so101_cf_v6flat_v3c_40g)."""
import os
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Circle

ROOT = str(Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c")))
rows = [json.loads(l) for l in open(f"{ROOT}/lerobot/so101_cf_v6flat_v3c_40g/meta/cf_episodes.jsonl")]
H = json.load(open(f"{ROOT}/manifest/heldout_eval_layouts.json"))
BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
cmap = LinearSegmentedColormap.from_list("blue", BLUE); cmap.set_bad("#ffffff")
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

XLIM, YLIM, B = (0.13, 0.42), (-0.16, 0.15), 0.01   # x forward from the base, y left (m); 1 cm cells
xe = np.arange(XLIM[0], XLIM[1] + 1e-9, B); ye = np.arange(YLIM[0], YLIM[1] + 1e-9, B)
objs = [("red_cube", "Red cube"), ("yellow_cube", "Yellow cube"), ("sharpener", "Pencil sharpener")]
hists = {}
for k, _ in objs:
    p = np.array([r["object_poses_initial"][k]["pos"][:2] for r in rows])
    h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=[xe, ye]); hists[k] = h
vmax = max(h.max() for h in hists.values())

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9), constrained_layout=True)
for ax, (k, title) in zip(axs, objs):
    h = np.ma.masked_equal(hists[k], 0)
    # robot's-eye top view: forward (x) up, robot's left (+y) on the left
    im = ax.pcolormesh(-ye, xe, h, cmap=cmap, vmin=1, vmax=vmax, edgecolors="#ffffff", linewidth=0.4)
    band = H["familiar_band"]["sharpener" if k == "sharpener" else "cube"]
    (x0, y0), (x1, y1) = band
    ax.add_patch(Rectangle((-y1, x0), y1 - y0, x1 - x0, fill=False, ec=TXT, lw=1.2, ls="--"))
    (wx0, wy0), (wx1, wy1) = H["wide_band"]
    ax.add_patch(Rectangle((-wy1, wx0), wy1 - wy0, wx1 - wx0, fill=False, ec=TXT2, lw=0.8, ls=":"))
    for c, (cx, cy) in H["cups_nominal_xy"].items():
        ax.add_patch(Circle((-cy, cx), 0.035, fill=False, ec=TXT2, lw=1.2))
        ax.text(-cy, cx, c.replace("_", " "), ha="center", va="center", fontsize=8, color=TXT2)
    ax.plot(0, 0.13, marker="^", ms=0, color=TXT2)
    ax.set_xlim(-YLIM[1], -YLIM[0]); ax.set_ylim(*XLIM); ax.set_aspect("equal")
    ax.set_title(f"{title}  (n = {int(hists[k].sum())} episodes)", fontsize=11, color=TXT, loc="left")
    ax.set_xticks(np.arange(-0.15, 0.16, 0.05)); ax.set_xticklabels([f"{(-v*100 if abs(v) > 1e-9 else 0):+.0f}" for v in np.arange(-0.15, 0.16, 0.05)])
    ax.set_yticks(np.arange(0.15, 0.43, 0.05)); ax.set_yticklabels([f"{v*100:.0f}" for v in np.arange(0.15, 0.43, 0.05)])
    ax.set_xlabel("y: left (+) / right (−) of the base, cm", fontsize=9, color=TXT2)
    ax.tick_params(colors=TXT2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel("x: forward from the robot base, cm", fontsize=9, color=TXT2)
cb = fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01); cb.outline.set_visible(False)
cb.set_label("episodes per 1 cm × 1 cm cell", color=TXT2, fontsize=9); cb.ax.tick_params(colors=TXT2, labelsize=8, length=0)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=TXT, ls="--", lw=1.2, label="real-demo workspace (familiar band)"),
                    Line2D([], [], color=TXT2, ls=":", lw=0.8, label="expanded sampling box"),
                    Line2D([], [], color=TXT2, marker="o", mfc="none", ls="", ms=9, label="cups (fixed)")],
           loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9, labelcolor=TXT2)
fig.suptitle("Initial object positions in the 240 synthetic demos (so101_cf_v6flat_v3c_40g), top view",
             x=0.01, ha="left", fontsize=13, color=TXT)
fig.savefig(f"{ROOT}/audit/placement_heatmap.png", dpi=150, bbox_inches="tight", facecolor="#ffffff")
same = np.array_equal(hists["red_cube"], hists["yellow_cube"])
print("red == yellow heatmap:", same, "| max per cell:", int(vmax), "| cells used:", {k: int((h > 0).sum()) for k, h in hists.items()})
