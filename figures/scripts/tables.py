"""Tables 1-3 as images in Medium's look (Source Serif 4, dark ink on white): pooled
graph comparison, GraphSAGE A -> B transfer, and trend features. Values are read from
the metrics.json files in runs/.
"""
import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
plt.rcParams["savefig.bbox"] = "standard"
from matplotlib import font_manager
plt.rcParams["font.family"] = ["Source Serif 4", "DejaVu Serif"]
INK, INK2, RULE = "#242424", "#6b6b6b", "#d9d9d9"   # Medium body text, secondary text, divider
R = ROOT + "runs/"
def sd(x): return np.std(x, ddof=1)

def table(path, header, rows, X, HA, width=7.6):
    n = len(rows)
    fig = plt.figure(figsize=(width, 0.95 + 0.56 * n)); ax = fig.add_axes([0.03, 0.03, 0.94, 0.94]); ax.axis("off"); ax.grid(False)
    ax.set_xlim(0, 1); ax.set_ylim(n + 0.7, -0.6)
    for x, h, t in zip(X, HA, header):
        ax.text(x, 0, t, ha=h, va="center", fontsize=15, fontweight="semibold", color=INK)
    ax.plot([0, 1], [0.5, 0.5], color=INK, lw=0.9)
    for i, r in enumerate(rows):
        y = i + 1.1
        for x, h, cell in zip(X, HA, r):
            txt, b = cell if isinstance(cell, tuple) else (cell, False)
            ax.text(x, y, txt, ha=h, va="center", fontsize=16, color=INK, fontweight="bold" if b else "normal")
        if i < n - 1: ax.plot([0, 1], [y + 0.5, y + 0.5], color=RULE, lw=0.7)
    ax.plot([0, 1], [n + 0.6, n + 0.6], color=INK, lw=0.9)
    fig.savefig(OUT + path, dpi=220, facecolor="white"); plt.close(fig)

# GraphSAGE A -> B
S = json.load(open(R + "graph_source_only_sage/metrics.json"))["results"]["A_to_B"]
G = [("clinical", "Clinical"), ("correlation", "Correlation"), ("hybrid", "Hybrid")]
vals = {g: {k: [S[g][s]["test"][h][m] for s in S[g]] for k, h, m in [("src", "A", "utility"), ("tu", "B", "utility"), ("ta", "B", "auroc")]} for g, _ in G}
best = {k: max(np.mean(vals[g][k]) for g, _ in G) for k in ("src", "tu", "ta")}
rows = [[n] + [(f"{np.mean(vals[g][k]):.3f} ± {sd(vals[g][k]):.3f}", np.mean(vals[g][k]) == best[k]) for k in ("src", "tu", "ta")] for g, n in G]
table("table2_sage_transfer.png", ["Graph (GraphSAGE)", "Utility on A", "Utility on B", "AUROC on B"],
      rows, [0.0, 0.5, 0.75, 1.0], ["left", "right", "right", "right"])
for r in rows: print(r)

# Trends
T = json.load(open(R + "graph_trend/metrics.json"))["results"]["all_hospitals"]
P = json.load(open(R + "graph_compare_seeds/metrics.json"))["results"]["all_hospitals"]
rows = []
for g, n in [("self", "No edges"), ("clinical", "Clinical"), ("hybrid", "Hybrid")]:
    seeds = list(T[g])
    f = lambda D, m: np.mean([D[g][s]["splits"]["test"][m] for s in seeds])
    rows.append([n, f"{f(P,'utility'):.3f}  →  {f(T,'utility'):.3f}", f"{f(P,'auroc'):.3f}  →  {f(T,'auroc'):.3f}"])
table("table3_trend_features.png", ["Graph", "Utility (base → trends)", "AUROC (base → trends)"],
      rows, [0.0, 0.66, 1.0], ["left", "right", "right"])

# Pooled graphs
G5 = [("self", "No edges (self-loops)"), ("clinical", "Clinical"), ("correlation", "Correlation"), ("hybrid", "Hybrid"), ("fully_connected", "Fully connected")]
st = {g: ([P[g][s]["splits"]["test"]["utility"] for s in P[g]], [P[g][s]["splits"]["test"]["auroc"] for s in P[g]]) for g, _ in G5}
bu = max(np.mean(st[g][0]) for g, _ in G5); ba = max(np.mean(st[g][1]) for g, _ in G5)
rows = [[n, str(P[g]["230"]["undirected_edges"]), (f"{np.mean(st[g][0]):.3f} ± {sd(st[g][0]):.3f}", np.mean(st[g][0]) == bu),
         (f"{np.mean(st[g][1]):.3f} ± {sd(st[g][1]):.3f}", np.mean(st[g][1]) == ba)] for g, n in G5]
table("table1_pooled_graphs.png", ["Graph", "Edges", "Test utility", "Test AUROC"], rows, [0.0, 0.47, 0.73, 1.0], ["left", "right", "right", "right"])
for r in rows: print(r, seeds)
