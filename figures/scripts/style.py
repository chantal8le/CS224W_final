"""Shared style for every blog figure: colors, fonts, chart defaults and output paths.

Palette (also used for the clinical edge groups everywhere): blue, orange, aqua,
yellow, magenta, green, violet; red marks sepsis.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from matplotlib import font_manager

# Paths: these scripts live in figures/scripts/, the repo root is two levels up.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..")) + os.sep
OUT = os.path.join(ROOT, "figures") + os.sep
FONTS = os.path.join(HERE, "fonts")

# Fonts: Inter for charts, Source Serif 4 for tables (to match Medium's body text).
# Use them if installed or placed in figures/scripts/fonts/; otherwise matplotlib
# falls back to DejaVu, which changes the look but not the content.
for d in (None, FONTS):
    for f in font_manager.findSystemFonts(fontpaths=d) if (d is None or os.path.isdir(d)) else []:
        if "Inter" in os.path.basename(f) or "SourceSerif4" in os.path.basename(f):
            font_manager.fontManager.addfont(f)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647"
TEXT, TEXT2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlecolor": TEXT, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    "legend.frameon": False,
})
