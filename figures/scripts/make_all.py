"""Rebuild every blog figure and table into figures/.

Run from anywhere:  python figures/scripts/make_all.py
Figures 1 and 2 need data/train/ from make_split.py (one stay, p000283); every
other figure only reads the saved results in runs/.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["overview.py", "stay.py", "utility_fig.py", "diagrams.py", "graphs.py",
           "gif_attention.py", "results.py", "attention.py", "tables.py"]

for name in SCRIPTS:
    print(f"== {name}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, name)], check=True)
print("done: figures written to figures/")
