"""Figure 1 (GIF + static): one real ICU stay (p000283) replayed hour by hour as a 34-node
clinical graph feeding a GNN. Needs data/train/ from make_split.py.
"""
import os
import sys, io, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image
src = open(os.path.join(HERE, "graphs.py")).read()
exec(src[:src.index("fig, axes")])   # pos, CLIN, GCOL, SHORT, nodes, edge()
a = np.genfromtxt(ROOT + "data/train/training_setA/p000283.psv", delimiter="|", names=True)
T = len(a); label = a["SepsisLabel"]
obs = {n: ~np.isnan(a[n]) for n in nodes}
seen = {n: np.maximum.accumulate(obs[n].astype(int)) > 0 for n in nodes}

def draw(t, fig=None):
    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes([0.02, 0.15, 0.46, 0.71]); ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.35)
    for e, g in CLIN.items():
        p, q = tuple(e); edge(ax, p, q, GCOL[g], 1.3, alpha=0.55)
    for n, (x, y) in pos.items():
        if obs[n][t]: fc, ec = BLUE, BLUE
        elif seen[n][t]: fc, ec = "#cce3fd", BLUE
        else: fc, ec = "white", "#b8b8b8"
        ax.add_patch(Circle((x, y), 0.05, fc=fc, ec=ec, lw=1.3, zorder=5))
        an = np.arctan2(y, x); rot = np.degrees(an); ha = "left"
        if np.cos(an) < -1e-6: rot += 180; ha = "right"
        ax.text(1.1 * x, 1.1 * y, SHORT.get(n, n), rotation=rot, rotation_mode="anchor", ha=ha, va="center", fontsize=6.6, color=TEXT2)
    fig.text(0.03, 0.95, f"Hour {t + 1} of the ICU stay", fontsize=14, fontweight="semibold", color=TEXT, va="top")
    fig.text(0.03, 0.905, "Each hour becomes a 34-node graph (clinical edges shown).", fontsize=10, color=TEXT2, va="top")
    # legend
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="none", marker="o", markersize=8, markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=1.2, label=lab)
          for fc, ec, lab in [(BLUE, BLUE, "measured this hour"), ("#cce3fd", BLUE, "last value carried forward"), ("white", "#b8b8b8", "not measured yet")]]
    fig.legend(handles=hs, loc="center", bbox_to_anchor=(0.25, 0.115), ncol=3, fontsize=8.5, columnspacing=2.2, handletextpad=0.3, frameon=False, labelcolor=TEXT2)
    # timeline
    tl = fig.add_axes([0.05, 0.03, 0.9, 0.04]); tl.set_xlim(0, T); tl.set_ylim(0, 1); tl.axis("off")
    for h in range(T):
        tl.add_patch(Rectangle((h + 0.06, 0), 0.88, 1, fc="#ec4647" if label[h] else "#e6e6e6", ec="none"))
    tl.add_patch(Rectangle((t - 0.05, -0.35), 1.1, 1.7, fc="none", ec=TEXT, lw=1.6, clip_on=False))
    fig.text(0.05, 0.075, "Hours in the ICU", fontsize=8.5, color=TEXT2)
    fig.text(0.95, 0.075, "red = sepsis label on", fontsize=8.5, color=TEXT2, ha="right")
    # model + score
    fig.patches.append(FancyArrowPatch((0.45, 0.55), (0.52, 0.55), arrowstyle="-|>", mutation_scale=16, color="#7a7a7a", lw=1.6, transform=fig.transFigure, figure=fig))
    fig.patches.append(FancyBboxPatch((0.53, 0.43), 0.14, 0.24, boxstyle="round,pad=0,rounding_size=0.015", fc="#eef5fe", ec="#c9ddf6", lw=1.2, transform=fig.transFigure, figure=fig))
    fig.text(0.60, 0.585, "GNN", fontsize=14, fontweight="semibold", ha="center", va="center", color=TEXT)
    fig.text(0.60, 0.515, "message passing\n+ pooling", fontsize=9, ha="center", va="center", color=TEXT2)
    fig.patches.append(FancyArrowPatch((0.68, 0.55), (0.75, 0.55), arrowstyle="-|>", mutation_scale=16, color="#7a7a7a", lw=1.6, transform=fig.transFigure, figure=fig))
    fig.patches.append(FancyBboxPatch((0.76, 0.43), 0.14, 0.24, boxstyle="round,pad=0,rounding_size=0.015", fc="#fff1ea", ec="#f8cdb6", lw=1.2, transform=fig.transFigure, figure=fig))
    fig.text(0.83, 0.585, "Sepsis score", fontsize=12, fontweight="semibold", ha="center", va="center", color=TEXT)
    fig.text(0.83, 0.515, f"for hour {t + 1}\nalarm or no alarm", fontsize=9, ha="center", va="center", color=TEXT2)
    return fig

def img(fig, dpi=100):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=dpi); plt.close(fig); b.seek(0); return Image.open(b).convert("RGB")
frames = [img(draw(t)) for t in range(T)]
durs = [450] * T; durs[-1] = 2500
frames[0].save(OUT + "fig1_overview.gif", save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
f = draw(15); f.savefig(OUT + "fig1_overview_static.png", dpi=180); plt.close(f)
print("ok", T)
