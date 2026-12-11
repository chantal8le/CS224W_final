"""Figure 5: the five graph structures (no edges, clinical, correlation, hybrid, fully
connected). Clinical edges come from CLINICAL_GROUPS in compare_graphs.py; correlation
edges from runs/gat/correlation.npy with |r| >= 0.15. Also imported by overview.py and
attention.py for node layout and group colors.
"""
import os
import sys, re, ast, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Arc
SRC = ROOT
txt = open(SRC + "compare_graphs.py").read()
GROUPS = ast.literal_eval(re.search(r"CLINICAL_GROUPS = (\{.*?\n\})", txt, re.S).group(1))
PHYSIO = ["HR","O2Sat","Temp","SBP","MAP","DBP","Resp","EtCO2","BaseExcess","HCO3","FiO2","pH","PaCO2","SaO2","AST","BUN",
 "Alkalinephos","Calcium","Chloride","Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium","Phosphate","Potassium",
 "Bilirubin_total","TroponinI","Hct","Hgb","PTT","WBC","Fibrinogen","Platelets"]
corr = np.load(SRC + "runs/gat/correlation.npy")
iu = np.triu(np.abs(corr) >= 0.15, k=1)
CORR = {(PHYSIO[i], PHYSIO[j]) for i, j in zip(*np.where(iu))}
assert len(CORR) == 91, len(CORR)
CLIN = {}
for g, pairs in GROUPS.items():
    for a, b in pairs: CLIN[frozenset((a, b))] = g
assert len(CLIN) == 47
CORRS = {frozenset(p) for p in CORR}
assert len(CORRS | set(CLIN)) == 112 and len(CORRS & set(CLIN)) == 26
GCOL = {"circulation": BLUE, "respiration": ORANGE, "kidney": AQUA, "liver": YELLOW, "blood": MAGENTA, "electrolytes": GREEN, "shock": VIOLET}
GNAME = {"circulation": "Circulation", "respiration": "Respiration & acid–base", "kidney": "Kidney", "liver": "Liver",
         "blood": "Blood", "electrolytes": "Electrolytes", "shock": "Shock"}
ORDER = [("circulation", ["HR","SBP","MAP","DBP","TroponinI","Temp"]),
         ("respiration", ["Resp","O2Sat","SaO2","FiO2","EtCO2","PaCO2","pH","HCO3","BaseExcess"]),
         ("shock", ["Lactate"]), ("kidney", ["Creatinine","BUN","Phosphate","Potassium"]),
         ("electrolytes", ["Magnesium","Calcium","Chloride"]), ("liver", ["AST","Alkalinephos","Bilirubin_total","Bilirubin_direct"]),
         ("blood", ["Hct","Hgb","WBC","Platelets","Fibrinogen","PTT"]), (None, ["Glucose"])]
SHORT = {"Bilirubin_total": "Bili (tot)", "Bilirubin_direct": "Bili (dir)", "Alkalinephos": "AlkPhos", "TroponinI": "Troponin",
         "BaseExcess": "BaseExc", "Creatinine": "Creat", "Fibrinogen": "Fibrin", "Platelets": "Plt", "Magnesium": "Mg",
         "Calcium": "Ca", "Chloride": "Cl", "Potassium": "K", "Phosphate": "Phos"}
nodes = [n for _, ns in ORDER for n in ns]; assert sorted(nodes) == sorted(PHYSIO)
ang = {n: np.pi / 2 - 2 * np.pi * k / len(nodes) for k, n in enumerate(nodes)}
pos = {n: (np.cos(a), np.sin(a)) for n, a in ang.items()}

def edge(ax, a, b, color, lw, alpha=1, ls="-", z=1, k=0.25):
    (x1, y1), (x2, y2) = pos[a], pos[b]
    # gentle curve toward the center
    t = np.linspace(0, 1, 30); cx, cy = (x1 + x2) * k, (y1 + y2) * k
    xs = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
    ys = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, ls=ls, zorder=z, solid_capstyle="round")

def base(ax, title, sub, labels=True):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=46, color="#4a4a4a", edgecolor="white", linewidth=1.5, zorder=5)
        if labels:
            a = ang[n]; r = 1.13
            rot = np.degrees(a); ha = "left"
            if np.cos(a) < -1e-6: rot += 180; ha = "right"
            ax.text(r * np.cos(a), r * np.sin(a), SHORT.get(n, n), rotation=rot, rotation_mode="anchor",
                    ha=ha, va="center", fontsize=6.6, color=TEXT2)
    ax.set_title(f"{title}", loc="center", fontsize=12.5, pad=2)
    ax.text(0, -1.52, sub, ha="center", va="top", fontsize=9.5, color=TEXT2)

fig, axes = plt.subplots(2, 3, figsize=(14, 9.6)); axes = axes.ravel()
# 1 self
ax = axes[0]; base(ax, "No edges", "0 edges · each node updates on its own")
for n, (x, y) in pos.items():
    ax.add_patch(plt.Circle((x * 1.045, y * 1.045), 0.045, fill=False, color=GRAY, lw=0.9, zorder=4))
# 2 clinical
ax = axes[1]; base(ax, "Clinical", "47 edges · chosen from physiology")
for e, g in CLIN.items():
    a, b = tuple(e); edge(ax, a, b, GCOL[g], 1.6)
# 3 correlation
ax = axes[2]; base(ax, "Correlation", "91 edges · |r| ≥ 0.15 on training data")
for a, b in CORR:
    i, j = PHYSIO.index(a), PHYSIO.index(b)
    edge(ax, a, b, "#5f5f5f", 0.6 + 2.2 * min(abs(corr[i, j]), 0.9), alpha=0.75)
# 4 hybrid
ax = axes[3]; base(ax, "Hybrid", "112 edges · clinical + correlation (26 shared)")
for e in CORRS - set(CLIN):
    a, b = tuple(e); edge(ax, a, b, "#8a8a8a", 0.9, alpha=0.7)
for e, g in CLIN.items():
    a, b = tuple(e); edge(ax, a, b, GCOL[g], 1.6, z=2)
# 5 full
ax = axes[4]; base(ax, "Fully connected", "561 edges · every pair of variables")
for i in range(len(nodes)):
    for j in range(i + 1, len(nodes)): edge(ax, nodes[i], nodes[j], "#8a8a8a", 0.3, alpha=0.35, k=0.5)
# legend panel
ax = axes[5]; ax.axis("off")
h = [Line2D([0], [0], color=GCOL[g], lw=3, label=GNAME[g]) for g in GCOL]
h += [Line2D([0], [0], color="#5f5f5f", lw=2, label="Correlation edge (wider = stronger |r|)"),
      Line2D([0], [0], color="#8a8a8a", lw=1.2, label="Data-driven or all-pairs edge"),
      Line2D([0], [0], marker="o", color="w", markerfacecolor="#4a4a4a", markersize=8, label="Variable (34 nodes)")]
ax.legend(handles=h, loc="center left", fontsize=10.5, title="Clinical edge groups", title_fontsize=11, alignment="left", labelspacing=0.8)
fig.subplots_adjust(wspace=0.05, hspace=0.18)
fig.savefig(OUT + "fig5_graph_structures.png"); plt.close(fig)
print("ok")
