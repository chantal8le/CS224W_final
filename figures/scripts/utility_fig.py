"""Figure 3: reward for predicting sepsis at each hour relative to onset, using the
challenge utility parameters from utility.py.
"""
import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
dt = np.linspace(-20, 8, 2801)
M1, B1, M2, B2, M3, B3 = 1/6, 2.0, -1/9, 1/3, -2/9, -4/3
pos = np.where(dt <= -6, np.maximum(M1 * dt + B1, -0.05), np.where(dt <= 3, M2 * dt + B2, 0.0))
neg = np.where((dt > -6) & (dt <= 3), M3 * dt + B3, 0.0)
fig, ax = plt.subplots(figsize=(10, 5))
ax.axvspan(-12, 3, color="#f3f7fd", zorder=0)
ax.axhline(0, color="#bdbdbd", lw=1)
for x, lab in [(-12, "12 h before"), (-6, "6 h before\n(label turns on)"), (0, "Sepsis onset"), (3, "3 h after")]:
    ax.axvline(x, color="#d0d0d0", lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(x, 1.2, lab, ha="center", va="bottom", fontsize=9, color=TEXT2)
ax.plot(dt, pos, color=BLUE, lw=2.4, zorder=3)
ax.plot(dt, neg, color=ORANGE, lw=2.4, zorder=3)
ax.plot([-20, 8], [-0.05, -0.05], color=GRAY, lw=1.6, ls=(0, (5, 3)), zorder=2)
ax.scatter([-6], [1], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=4)
ax.annotate("Maximum reward: +1", (-6, 1), xytext=(-14.5, 0.93), fontsize=9.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
ax.text(-19.7, 0.07, "Alarm too early: −0.05", fontsize=9.5, color=TEXT, va="bottom")
ax.text(4.4, 0.33, "Alarm\n(septic patient)", color=BLUE, fontsize=10, fontweight="semibold", va="center")
ax.text(3.6, -1.55, "No alarm\n(septic patient):\nmissed sepsis\nfalls to −2", color=ORANGE, fontsize=10, fontweight="semibold", va="center")
ax.text(-19.7, -0.2, "Alarm for a patient who never develops sepsis: −0.05 every hour", color=TEXT2, fontsize=9.5, va="top")
ax.text(-11.8, -1.95, "Scoring window", color="#2370cd", fontsize=9, va="bottom")
ax.set_xlim(-20, 8); ax.set_ylim(-2.15, 1.45)
ax.set_xticks(range(-18, 9, 3)); ax.set_xlabel("Hours relative to sepsis onset", fontsize=10)
ax.set_ylabel("Utility for that hour", fontsize=10)
ax.set_title("PhysioNet 2019 utility: reward for each hourly prediction", pad=34)
fig.tight_layout(); fig.savefig(OUT + "fig3_utility.png"); plt.close(fig)
print("ok")
