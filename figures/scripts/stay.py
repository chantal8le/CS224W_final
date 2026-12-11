"""Figure 2: which of the 34 variables were measured each hour for stay p000283, with the
sepsis label and the share of hours each variable was measured. Needs data/train/.
"""
import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
f = ROOT + "data/train/training_setA/p000283.psv"
a = np.genfromtxt(f, delimiter="|", names=True)
ORDER = ["HR","SBP","MAP","DBP","TroponinI","Temp","Resp","O2Sat","SaO2","FiO2","EtCO2","PaCO2","pH","HCO3","BaseExcess",
         "Lactate","Creatinine","BUN","Phosphate","Potassium","Magnesium","Calcium","Chloride","AST","Alkalinephos",
         "Bilirubin_total","Bilirubin_direct","Hct","Hgb","WBC","Platelets","Fibrinogen","PTT","Glucose"]
SHORT = {"Bilirubin_total": "Bili (tot)", "Bilirubin_direct": "Bili (dir)", "Alkalinephos": "AlkPhos", "TroponinI": "Troponin", "BaseExcess": "BaseExc"}
obs = np.array([~np.isnan(a[v]) for v in ORDER]).astype(float)
label = a["SepsisLabel"]; T = obs.shape[1]
fig, (axl, ax) = plt.subplots(2, 1, figsize=(11, 8.6), gridspec_kw={"height_ratios": [1, 34], "hspace": 0.16, "left": 0.13, "right": 0.87, "top": 0.86, "bottom": 0.07}, sharex=True)
ax.imshow(obs, cmap=ListedColormap(["#ececec", "#257de0"]), aspect="auto", interpolation="nearest")
ax.set_xticks(np.arange(-0.5, T, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(ORDER), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2); ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)
ax.set_yticks(range(len(ORDER)), [SHORT.get(v, v) for v in ORDER], fontsize=8.5)
ax.set_xticks(range(0, T, 5), [str(t + 1) for t in range(0, T, 5)])
ax.set_xlabel("Hour in the ICU", fontsize=10)
for s in ax.spines.values(): s.set_visible(False)
pct = obs.mean(1) * 100
for i, p in enumerate(pct): ax.text(T - 0.2, i, f"{p:.0f}%", va="center", ha="left", fontsize=8, color=TEXT2)
ax.text(T - 0.2, -0.75, "% of hours\nmeasured", fontsize=8, color=TEXT2, ha="left", va="bottom")
axl.imshow(label[None, :], cmap=ListedColormap(["#f6f6f6", "#ec4647"]), aspect="auto", interpolation="nearest")
axl.set_yticks([0], ["Sepsis label"], fontsize=8.5); axl.grid(False)
for s in axl.spines.values(): s.set_visible(False)
axl.tick_params(axis="x", length=0, labelbottom=False)
axl.set_title(f"One ICU stay, hour by hour ({T} hours, {obs.mean() * 100:.0f}% of entries measured)", pad=30, loc="center")
axl.legend(handles=[Patch(color="#257de0", label="Measured"), Patch(color="#ececec", label="Missing"),
                    Patch(color="#ec4647", label="Sepsis label on (from 6 h before onset)")],
           loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=9, handlelength=1, borderaxespad=0)
fig.savefig(OUT + "fig2_patient_stay.png", bbox_inches=None); plt.close(fig)
print("ok", obs.mean())
