"""Figures 10 and 11: layer-1 attention heatmaps (septic minus non-septic hours) and the
drop in test AUROC when each clinical edge group is removed, from
runs/attention_ablation/.
"""
import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.colors import LinearSegmentedColormap
exec(open(os.path.join(HERE, "graphs.py")).read().split("GCOL =")[0])  # PHYSIO, GROUPS, CLIN
GCOL = {"circulation": BLUE, "respiration": ORANGE, "kidney": AQUA, "liver": YELLOW, "blood": MAGENTA, "electrolytes": GREEN, "shock": VIOLET}
R = ROOT + "runs/attention_ablation/"
d = np.load(R + "attention_layer1.npz"); var = list(d["variables"])
ORDER = ["HR","SBP","MAP","DBP","TroponinI","Temp","Resp","O2Sat","SaO2","FiO2","EtCO2","PaCO2","pH","HCO3","BaseExcess",
         "Lactate","Creatinine","BUN","Phosphate","Potassium","Magnesium","Calcium","Chloride","AST","Alkalinephos",
         "Bilirubin_total","Bilirubin_direct","Hct","Hgb","WBC","Platelets","Fibrinogen","PTT","Glucose"]
SHORT = {"Bilirubin_total": "Bili (tot)", "Bilirubin_direct": "Bili (dir)", "Alkalinephos": "AlkPhos", "TroponinI": "Troponin", "BaseExcess": "BaseExc"}
idx = [var.index(v) for v in ORDER]
def reorder(m): return m[np.ix_(idx, idx)]
other, septic = reorder(d["layer1_other"]), reorder(d["layer1_septic"])
n = len(ORDER)
mask = np.eye(n, dtype=bool)
for e in CLIN:
    a, b = tuple(e); i, j = ORDER.index(a), ORDER.index(b); mask[i, j] = mask[j, i] = True
seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
div = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f7a5a5", "#ec4647", "#9b1c1d"])
for cm in (seq, div): cm.set_bad("#f6f6f6")
diff = septic - other; lim = np.nanmax(np.abs(diff[mask]))
m2 = mask.copy(); m2[n-1, n-1] = False
hi = max(other[m2].max(), septic[m2].max())
fig, axes = plt.subplots(1, 3, figsize=(19, 7.2))
panels = [(other, "Negative hours", seq, 0, hi, "Mean attention weight"), (septic, "Positive hours (sepsis label on)", seq, 0, hi, "Mean attention weight"),
          (diff, "Difference (positive − negative)", div, -lim, lim, "Change in weight")]
labels = [SHORT.get(v, v) for v in ORDER]
for ax, (m, title, cmap, lo, hi_, cl) in zip(axes, panels):
    im = ax.imshow(np.where(mask, m, np.nan), cmap=cmap, vmin=lo, vmax=hi_)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7.2); ax.set_yticks(range(n), labels, fontsize=7.2)
    ax.grid(False); ax.set_title(title, fontsize=12.5)
    ax.set_xlabel("Neighbor j (sends the message)", fontsize=10); ax.set_ylabel("Variable i (receives)", fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="max" if cmap is seq else "neither"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, colors=TEXT2)
    cb.set_label(cl, fontsize=9, color=TEXT2)
fig.tight_layout(); fig.savefig(OUT + "fig10_attention_heatmap.png"); plt.close(fig)

# ---------- Figure 11 ----------
r = json.load(open(R + "results.json"))["ablation"]
base = r["all clinical edges"]["auroc"]
NAME = {"circulation": "Circulation", "respiration": "Respiration & acid–base", "kidney": "Kidney", "liver": "Liver",
        "blood": "Blood", "electrolytes": "Electrolytes", "shock": "Shock"}
rows = [(NAME[g], base - r[f"without {g}"]["auroc"], GCOL[g], r[f"without {g}"]["undirected_edges"]) for g in NAME]
rows.sort(key=lambda t: t[1])
rows.append(("All clinical edges", base - r["no edges (self-loops only)"]["auroc"], "#6e6e6e", 0))
fig, ax = plt.subplots(figsize=(9, 4.8))
y = np.arange(len(rows))
ax.barh(y, [t[1] for t in rows], color=[t[2] for t in rows], height=0.6, edgecolor="white", linewidth=2)
ax.axvline(0, color="#bdbdbd", lw=1)
for yi, (name, v, c, e) in zip(y, rows):
    lab = f"{abs(v):.3f}" if abs(v) < 0.0005 else (f"{v:.3f}" if v > 0 else f"−{abs(v):.3f}")
    ax.text(max(v, 0) + 0.0006, yi, lab, va="center", ha="left", fontsize=9.5, color=TEXT)
ax.set_yticks(y, [f"{t[0]}" for t in rows]); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
ax.set_xlabel("Drop in test AUROC when the group is removed", fontsize=10)
ax.set_title(f"Edges removed from the trained clinical GAT (baseline AUROC {base:.3f})")
ax.set_xlim(-0.0025, 0.044)
fig.tight_layout(); fig.savefig(OUT + "fig11_edge_ablation.png"); plt.close(fig)
print("ok", lim, hi)
