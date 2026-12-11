"""Figure 4: pipeline diagram, hourly record -> 34-node graph -> GAT -> prediction.
Node values are copied from stay p000283, hour 4.
"""
import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
LIGHT = "#eef5fe"; EDGE = "#c9ddf6"

def box(ax, x, y, w, h, title, lines, fc=LIGHT, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11, fontweight="semibold", color=TEXT)
    for k, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.62 - k * 0.3, l, ha="center", va="top", fontsize=9, color=TEXT2)

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#7a7a7a", lw=1.4))

def mini_graph(ax, cx, cy, r, n=12, seed=3, measured=None):
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.2
    P = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
    for i, j in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (5, 3), (6, 7), (7, 8), (2, 6), (9, 10), (10, 11), (8, 9), (1, 4), (11, 0)]:
        ax.plot(*P[[i, j]].T, color="#9c9c9c", lw=1, zorder=1)
    for k, (x, y) in enumerate(P):
        on = measured[k] if measured is not None else rng.random() < 0.5
        ax.add_patch(Circle((x, y), r * 0.13, fc=BLUE if on else "white", ec=BLUE, lw=1.4, zorder=2))

# ---------------- Figure 4 ----------------
fig, ax = plt.subplots(figsize=(15, 4.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.6); ax.axis("off"); ax.grid(False)
# 1 hourly record
x0 = 0.2
box(ax, x0, 0.9, 2.6, 3.2, "Hourly ICU record", [])
ax.text(x0 + 1.3, 0.55, "values: Figure 2 stay, hour 4", fontsize=8, color=TEXT2, ha="center")
vals = [("HR", "83"), ("MAP", "73.5"), ("Temp", "—"), ("pH", "7.30"), ("Lactate", "1.0"), ("…", ""), ("Glucose", "—")]
for k, (n, v) in enumerate(vals):
    yy = 3.45 - k * 0.33
    ax.text(x0 + 0.35, yy, n, fontsize=9, color=TEXT, va="center")
    ax.text(x0 + 2.25, yy, v, fontsize=9, color=TEXT2 if v in ("—", "") else TEXT, va="center", ha="right")
ax.text(x0 + 1.3, 1.08, "34 variables (— = not measured)", fontsize=8, color=TEXT2, ha="center")
arrow(ax, 2.85, 2.5, 3.35, 2.5)
# 2 graph
box(ax, 3.4, 0.9, 2.9, 3.2, "Patient-hour graph", ["34 nodes, fixed edges (12 sketched)"])
mini_graph(ax, 4.85, 2.05, 0.8, measured=[1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1])
ax.text(4.85, 1.0, "node = [value, measured?, hours since]", fontsize=8, color=TEXT2, ha="center", va="bottom")
ax.add_patch(Circle((3.75, 0.55), 0.07, fc=BLUE, ec=BLUE)); ax.text(3.88, 0.55, "measured this hour", fontsize=8, color=TEXT2, va="center")
ax.add_patch(Circle((5.5, 0.55), 0.07, fc="white", ec=BLUE, lw=1.4)); ax.text(5.63, 0.55, "carried forward", fontsize=8, color=TEXT2, va="center")
arrow(ax, 6.35, 2.5, 6.85, 2.5)
# 3 GAT layers
box(ax, 6.9, 0.9, 2.4, 3.2, "2 GAT layers", ["Layer 1: 4 heads × 64", "Layer 2: 1 head × 64", "", "Each node mixes in", "its neighbors, weighted", "by learned attention"])
arrow(ax, 9.35, 2.5, 9.85, 2.5)
# 4 pool
box(ax, 9.9, 0.9, 1.9, 3.2, "Mean pool", ["34 node vectors", "→ one 64-d", "graph vector"])
arrow(ax, 11.85, 2.5, 12.35, 2.5)
# context
ax.add_patch(FancyBboxPatch((9.9, 0.05), 1.9, 0.62, boxstyle="round,pad=0,rounding_size=0.1", fc="#f6f6f6", ec="#dddddd", lw=1.2))
ax.text(10.85, 0.36, "7 context features\nage, sex, unit, ICU hour …", ha="center", va="center", fontsize=8, color=TEXT2)
ax.add_patch(FancyArrowPatch((11.85, 0.36), (12.9, 0.88), arrowstyle="-|>", mutation_scale=14, color="#7a7a7a", lw=1.4, connectionstyle="arc3,rad=0.25"))
# 5 head
box(ax, 12.4, 0.9, 2.4, 3.2, "Prediction head", ["concatenate 64 + 7", "→ linear layer", "→ sepsis score", "for this hour", "", "alarm if score >", "dev-chosen threshold"], fc="#fff1ea", ec="#f8cdb6")
ax.set_title("From an hourly ICU record to a prediction", fontsize=13)
fig.savefig(OUT + "fig4_pipeline.png"); plt.close(fig)
print("ok")
