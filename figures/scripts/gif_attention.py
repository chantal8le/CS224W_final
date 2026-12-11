"""Figure 6 (GIF + static): attention over lactate's neighbors, step by step, using the
real layer-1 attention weights in runs/attention_ablation/attention_layer1.npz
(average over non-septic hours vs septic hours).
"""
import os
import sys, io, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
from PIL import Image
plt.rcParams["savefig.bbox"] = "standard"
d = np.load(ROOT + "runs/attention_ablation/attention_layer1.npz"); V = list(d["variables"])
li = V.index("Lactate")
NB = [("HR", VIOLET), ("SBP", VIOLET), ("MAP", VIOLET), ("Creatinine", VIOLET), ("pH", ORANGE), ("HCO3", ORANGE), ("BaseExcess", ORANGE)]
NAME = {"BaseExcess": "Base\nexcess"}
neg = {n: d["layer1_other"][li, V.index(n)] for n, _ in NB}; neg["Lactate"] = d["layer1_other"][li, li]
pos_ = {n: d["layer1_septic"][li, V.index(n)] for n, _ in NB}; pos_["Lactate"] = d["layer1_septic"][li, li]
R = 1.9
ang = np.pi / 2 + np.linspace(0, 2 * np.pi, len(NB), endpoint=False)
P = {n: (R * np.cos(a), R * np.sin(a)) for (n, _), a in zip(NB, ang)}
STEPS = ["Neighbors", "Attention weights", "Message passing", "During sepsis hours"]
SUBS = ["In the clinical graph, lactate is connected to 7 other variables.",
        "The GAT scores each neighbor; scores become weights that sum to 1.",
        "Each neighbor sends a message scaled by its weight; lactate adds them up.",
        "Septic hours: more weight on HR and creatinine (▲), less on MAP and base excess (▼)."]
NR, CR = 0.42, 0.5   # neighbor / center radius

def frame(step, w=None, dots=None, glow=0.0, deltas=False):
    fig = plt.figure(figsize=(7.4, 6.4))
    # step indicator
    xs = np.linspace(0.14, 0.86, 4)
    top = fig.add_axes([0, 0, 1, 1]); top.set_xlim(0, 7.4); top.set_ylim(0, 6.4); top.axis("off"); top.grid(False); top.set_zorder(-1)
    for k, (x, s) in enumerate(zip(xs, STEPS)):
        cur = k == step
        top.add_patch(Circle((x * 7.4, 0.945 * 6.4), 0.12, fc=BLUE if k <= step else "white", ec=BLUE if k <= step else "#c4c4c4", lw=1.3))
        fig.text(x, 0.945, str(k + 1), ha="center", va="center", fontsize=9, color="white" if k <= step else TEXT2, fontweight="semibold")
        fig.text(x, 0.9, s, ha="center", va="center", fontsize=9.5, color=TEXT if cur else TEXT2, fontweight="semibold" if cur else "normal")
    fig.text(0.5, 0.845, SUBS[step], ha="center", va="center", fontsize=10.5, color=TEXT)
    side = 0.72 * 6.4 / 7.4
    ax = fig.add_axes([0.5 - side / 2, 0.08, side, 0.72]); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    for n, c in NB:
        x, y = P[n]; u = np.array([x, y]) / R
        a0 = np.array([x, y]) - u * (NR + 0.05); a1 = u * (CR + 0.08)
        if w is None:
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#c4c4c4", lw=2, zorder=1)
        else:
            ax.add_patch(FancyArrowPatch(tuple(a0), tuple(a1), arrowstyle="-|>", mutation_scale=8 + 45 * w[n], lw=0.5 + 45 * w[n],
                                         color=c, alpha=0.85, shrinkA=0, shrinkB=0, zorder=1))
            m = (a0 + a1) / 2; perp = np.array([-u[1], u[0]]) * 0.3
            lab = f"{w[n]:.2f}"
            if deltas:
                dd = pos_[n] - neg[n]
                if abs(dd) >= 0.015: lab += ("  ▲" if dd > 0 else "  ▼")
            pu = perp / 0.3
            ha = "left" if pu[0] > 0.3 else ("right" if pu[0] < -0.3 else "center")
            va = "bottom" if pu[1] > 0.3 else ("top" if pu[1] < -0.3 else "center")
            ax.text(*(m + pu * 0.2), lab, fontsize=9.5, color=TEXT, ha=ha, va=va, zorder=6)
        if dots is not None:
            t = dots; p = a0 + (a1 - a0) * t
            ax.add_patch(Circle(tuple(p), 0.04 + 0.55 * w[n], fc=c, ec="white", lw=1, zorder=7, alpha=1 - 0.3 * t))
        ax.add_patch(Circle((x, y), NR, fc="white", ec=c, lw=2, zorder=3))
        ax.text(x, y, NAME.get(n, n), ha="center", va="center", fontsize=8.6 if n != "Creatinine" else 7.6, color=TEXT, zorder=4, linespacing=0.95)
    if glow > 0:
        ax.add_patch(Circle((0, 0), CR + 0.3 * glow, fc=BLUE, ec="none", alpha=0.18 * glow, zorder=2))
    ax.add_patch(Circle((0, 0), CR, fc=BLUE, ec="white", lw=2, zorder=5))
    ax.text(0, 0.1 if w is not None else 0, "Lactate", ha="center", va="center", fontsize=10, color="white", fontweight="semibold", zorder=6)
    if w is not None:
        ax.text(0, -0.17, f"self {w['Lactate']:.2f}", ha="center", va="center", fontsize=8, color="white", zorder=6)
    ax.plot([], [], color=VIOLET, lw=3, label="Shock edge"); ax.plot([], [], color=ORANGE, lw=3, label="Respiration & acid–base edge")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="center", bbox_to_anchor=(0.5, 0.045), ncol=2, fontsize=9, frameon=False)
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=110); plt.close(fig); b.seek(0); return Image.open(b).convert("RGB")

F, D = [], []
def add(im, ms): F.append(im); D.append(ms)
add(frame(0), 2500)
add(frame(1, neg), 3500)
for t in np.linspace(0, 1, 12):
    add(frame(2, neg, dots=t, glow=max(0, (t - 0.7) / 0.3)), 110)
add(frame(2, neg, glow=1.0), 2200)
for t in np.linspace(0, 1, 6)[1:]:
    w = {k: (1 - t) * neg[k] + t * pos_[k] for k in neg}
    add(frame(3, w), 150)
add(frame(3, pos_, deltas=True), 4000)
F[0].save(OUT + "fig6_attention_lactate.gif", save_all=True, append_images=F[1:], duration=D, loop=0, optimize=True)
frame(1, neg).save(OUT + "fig6_attention_lactate_static.png")
print(len(F))
