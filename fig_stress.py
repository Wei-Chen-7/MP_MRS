"""Figure of the stress set: the intervals before (B) and after the repair (D) in E2 and E6.

Written by Claude. Run: python fig_stress.py   (after stress.py) -> figures/stress.png
Every line is the 90 % interval of one sample with GABA. It contains the truth if it crosses the diagonal
(B and D are moved a little to the sides, so that they don't cover each other).
"""
import csv

import matplotlib
import numpy as np

matplotlib.rcdefaults()  # do not let the settings of one computer change the figure
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, GRAY, LIGHT = "#257de0", "#191919", "#666666", "#b5b5b5"
WHAT = {"E2": "E2, wrong pH", "E6": "E6, bad water suppression"}

with open("results/stress.csv") as file:
    rows = [r for r in csv.DictReader(file) if float(r["truth"]) > 0]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True, layout="constrained")
for ax, (experiment, what) in zip(axes, WHAT.items()):
    ax.plot([0, 1.08], [0, 1.08], color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
    for method, color, shift, width in (("B", GRAY, -0.007, 1.6), ("D", BLUE, 0.007, 3.2)):
        mine = [r for r in rows if r["method"] == method and r["series"] == experiment]
        truth, low, high, hit = [np.array([float(r[k]) for r in mine]) for k in ("truth", "low", "high", "hit")]
        ax.vlines(truth + shift, low, high, color=color, lw=width,
                  label=f"{'before' if method == 'B' else 'after the repair'} ({method}): {hit.sum():.0f} of {len(hit)} contain the truth")
    ax.set_title(what, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("true GABA/NAA", color=GRAY)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LIGHT)
    ax.tick_params(colors=GRAY)
axes[0].annotate("truth", (0.98, 0.98), xytext=(-6, 4), textcoords="offset points", color=GRAY, fontsize=9, ha="right")
axes[0].set_ylabel("90 % interval for GABA/NAA", color=GRAY)
axes[0].set(xlim=(0, 1.08), ylim=(-0.4, 2.2))
fig.savefig("figures/stress.png", dpi=160, metadata={"Software": None})
print("-> figures/stress.png")
