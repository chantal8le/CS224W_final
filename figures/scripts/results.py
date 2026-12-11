"""Figures 7, 8, 9: test utility / AUROC (mean +/- sample SD over seeds) for the graph
comparison (runs/graph_compare_seeds), source-only hospital transfer
(runs/graph_source_only) and GCN / GraphSAGE / GAT (runs/graph_arch).
"""
import os
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
R = ROOT + "runs/"
G = ["self", "clinical", "correlation", "hybrid", "fully_connected"]
LAB = {"self": "No edges", "clinical": "Clinical", "correlation": "Correlation", "hybrid": "Hybrid", "fully_connected": "Fully\nconnected"}
def stats(vals): return np.mean(vals), np.std(vals, ddof=1)

def dots(ax, xs, ms, ss, color, label=None, fmt="{:.3f}", labels=True, below=False):
    ax.errorbar(xs, ms, yerr=ss, fmt="none", ecolor=color, elinewidth=2, capsize=0, zorder=2)
    ax.scatter(xs, ms, s=70, color=color, edgecolor="white", linewidth=2, zorder=3, label=label)
    if labels:
        for x, m, s in zip(xs, ms, ss):
            ax.annotate(fmt.format(m), (x, m - s if below else m + s), xytext=(0, -6 if below else 6), textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=9.5, color=TEXT)

# ---------- Figure 7 ----------
P = json.load(open(R + "graph_compare_seeds/metrics.json"))["results"]["all_hospitals"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (key, title) in zip(axes, [("auroc", "Test AUROC"), ("utility", "Test normalized utility")]):
    st = [stats([P[g][s]["splits"]["test"][key] for s in P[g]]) for g in G]
    x = np.arange(len(G))
    ax.axhline(st[0][0], color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    dots(ax, x, [m for m, _ in st], [s for _, s in st], BLUE)
    ax.set_xticks(x, [LAB[g] for g in G]); ax.set_title(title)
    lo = min(m - s for m, s in st); hi = max(m + s for m, s in st); pad = (hi - lo) * 0.35
    ax.set_ylim(lo - pad, hi + pad)
    ax.text(len(G) - 0.5, st[0][0], "no-edge baseline", color=TEXT2, fontsize=9, va="bottom", ha="right")
fig.tight_layout(); fig.savefig(OUT + "fig7_graph_comparison.png"); plt.close(fig)

# ---------- Figure 8 ----------
S = json.load(open(R + "graph_source_only/metrics.json"))["results"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
dirs = [("A_to_B", "B", "Train A → test B", BLUE, -0.12), ("B_to_A", "A", "Train B → test A", ORANGE, 0.12)]
for ax, (key, title) in zip(axes, [("auroc", "AUROC on the unseen hospital"), ("utility", "Utility on the unseen hospital")]):
    x = np.arange(len(G)); lo, hi = 9, -9
    for d, tgt, lab, c, off in dirs:
        st = [stats([S[d][g][s]["test"][tgt][key] for s in S[d][g]]) for g in G]
        dots(ax, x + off, [m for m, _ in st], [s for _, s in st], c, label=lab, labels=False)
        lo = min(lo, min(m - s for m, s in st)); hi = max(hi, max(m + s for m, s in st))
    ax.set_xticks(x, [LAB[g] for g in G]); ax.set_title(title)
    pad = (hi - lo) * 0.12; ax.set_ylim(lo - pad, hi + pad)
axes[0].legend(loc="lower left", fontsize=9.5, handletextpad=0.2)
fig.tight_layout(); fig.savefig(OUT + "fig8_hospital_transfer.png"); plt.close(fig)

# ---------- Figure 9 ----------
A = json.load(open(R + "graph_arch/metrics.json"))["results"]
GG = ["clinical", "correlation", "hybrid"]; seeds = ["230", "231", "232"]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
x = np.arange(len(GG))
base = stats([P["self"][s]["splits"]["test"]["utility"] for s in seeds])[0]
ax.axhline(base, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(2.45, base, f"GAT, no edges ({base:.3f})", color=TEXT2, fontsize=9, va="bottom", ha="right")
series = [("GCN", BLUE, lambda g: [A["gcn/all_hospitals"][g][s] for s in seeds]),
          ("GraphSAGE", ORANGE, lambda g: [A["sage/all_hospitals"][g][s] for s in seeds]),
          ("GAT", AQUA, lambda g: [P[g][s] for s in seeds])]
for i, (lab, c, get) in enumerate(series):
    st = [stats([r["splits"]["test"]["utility"] for r in get(g)]) for g in GG]
    dots(ax, x + (i - 1) * 0.22, [m for m, _ in st], [s for _, s in st], c, label=lab, below=(lab == "GCN"))
ax.set_xticks(x, [LAB[g] for g in GG]); ax.set_title("Test normalized utility by message-passing layer")
ax.set_ylim(0.268, 0.330); ax.set_xlim(-0.5, 2.5)
ax.legend(loc="upper right", ncol=3, fontsize=9.5, handletextpad=0.2, bbox_to_anchor=(1, 1.02))
fig.tight_layout(); fig.savefig(OUT + "fig9_architectures.png"); plt.close(fig)
print("ok")
