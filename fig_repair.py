"""The main figure: coverage and width of the 90 % intervals, before and after the repair.

Written by Claude. Run: python fig_repair.py   (after score_all.py and rivals.py) -> figures/repair.png
Gray: methods that only see the spectrum itself. Blue: methods that learned from the other experiments.
Big dot: all spectra with GABA. Line: 95 % range from drawing whole experiments. Small dots: single experiments.
Dashed line in the right part: the score of an interval that never looks at the spectrum (rivals.py, added later).
"""
import csv

import matplotlib
import numpy as np

matplotlib.rcdefaults()  # do not let the settings of one computer change the figure
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TINT, INK, GRAY, LIGHT = "#257de0", "#a5cbf8", "#191919", "#666666", "#b5b5b5"
LABELS = {
    "A": "A  least squares,\nnoise from the empty part",
    "B": "B  least squares,\nnoise from the misfit",
    "C": "C  full posterior (NUTS)",
    "D": "D  C + uncertain gain",
    "E": "E  D + uncertain offset",
    "F": "F  B, stretched\n(conformal, by groups)",
    "G": "G  E, stretched\n(conformal, by groups)",
}

with open("results/coverage.csv") as file:
    rows = {r["method"]: r for r in csv.DictReader(file) if r["analysis"] == "all 11 experiments" and float(r["level"]) == 0.9}
with open("results/per_experiment.csv") as file:
    single = [(r["method"], 100 * int(r["hits"]) / int(r["spectra"])) for r in csv.DictReader(file)]
with open("results/intervals.csv") as file:
    truth = [float(r["truth"]) for r in csv.DictReader(file) if r["method"] == "B" and r["level"] == "0.9"]
typical = float(np.median([t for t in truth if t > 0]))
with open("results/rivals.csv") as file:
    no_spectrum = next(float(r["score"]) for r in csv.DictReader(file)
                       if r["analysis"] == "all 11 experiments" and r["method"] == "no spectrum")

fig, axes = plt.subplots(1, 3, figsize=(11, 0.9 + 0.62 * len(rows)), sharey=True, layout="constrained", width_ratios=[1.35, 1, 1])
titles = ("How often is the true GABA/NAA inside? (%)", "Width of the interval (median)", "Interval score (lower is better)")
rng = np.random.default_rng(0)
for ax, name, title, factor in zip(axes, ("coverage", "width", "score"), titles, (100, 1, 1)):
    for k, (method, r) in enumerate(rows.items()):
        color = BLUE if method in "DEFG" else GRAY
        value, low, high = [factor * float(r[name + end]) for end in ("", "_low", "_high")]
        if name == "coverage":
            dots = np.array([share for m, share in single if m == method])
            # Below the line, so that no number covers them. Moved up and down by chance, or equal ones hide each other.
            ax.scatter(dots, k + rng.uniform(0.17, 0.38, dots.size), s=16, color=TINT if color == BLUE else "#c4c4c4", lw=0, zorder=1)
        ax.plot([low, high], [k, k], color=color, lw=2, zorder=2, solid_capstyle="round")
        ax.scatter(value, k, s=70, color=color, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"{value:.0f} %" if name == "coverage" else f"{value:.2f}", (value, k), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=INK, fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=GRAY)
axes[0].axvline(90, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
axes[0].annotate("promised", (90, -0.62), xytext=(-4, 0), textcoords="offset points", color=GRAY, fontsize=9, ha="right", va="center")
axes[1].axvline(typical, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
axes[1].annotate(f"typical true value: {typical:.2f}", (typical, -0.62), xytext=(4, 0), textcoords="offset points", color=GRAY,
                 fontsize=9, va="center")
axes[2].axvline(no_spectrum, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
axes[2].annotate(f"without any spectrum: {no_spectrum:.2f}", (no_spectrum, -0.62), xytext=(4, 0), textcoords="offset points",
                 color=GRAY, fontsize=9, va="center")
axes[0].set(xlim=(-2, 103), yticks=range(len(rows)), ylim=(len(rows) - 0.5, -0.8))
axes[0].set_yticklabels([LABELS[m] for m in rows], color=INK, fontsize=9.5)
for ax in axes[1:]:
    ax.set_xlim(0, 1.06 * ax.get_xlim()[1])
fig.supxlabel(f"90 % intervals for GABA/NAA. Big dot: all {rows['B']['spectra']} spectra. Line: 95 % range from drawing whole "
              "experiments. Small dots: single experiments.", color=GRAY, fontsize=9)
fig.savefig("figures/repair.png", dpi=160, metadata={"Software": None})
print("-> figures/repair.png")
