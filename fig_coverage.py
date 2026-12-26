"""Stage 2, figures: are the usual error bars honest? Two figures from the result tables.

Written by Claude. Run: python fig_coverage.py   (after score_all.py)
figures/coverage.png   what the intervals promise, what they keep, and how wide they are
figures/estimates.png  every estimate beside its true value, one panel per experiment
"""
import csv

import matplotlib
import numpy as np

matplotlib.rcdefaults()  # do not let the settings of one computer change the figure
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, GRAY, LIGHT = "#257de0", "#191919", "#666666", "#b5b5b5"
SAVE = {"dpi": 160, "metadata": {"Software": None}}  # no version number in the file


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LIGHT)
    ax.tick_params(colors=GRAY)


with open("results/coverage.csv") as file:
    rows = [r for r in csv.DictReader(file) if r["analysis"] == "all 11 experiments" and r["method"] in "AB"]
names = {"A": "noise from the empty part", "B": "noise from the misfit"}
colors = {"A": GRAY, "B": BLUE}

# Figure 1: coverage and width
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.4), layout="constrained")
left.plot([0, 100], [0, 100], color=LIGHT, lw=1, zorder=0)
left.annotate("honest", (64, 64), xytext=(-4, 6), textcoords="offset points", color=GRAY, fontsize=9, ha="right")
for method, offset in (("A", -0.8), ("B", 0.8)):
    mine = [r for r in rows if r["method"] == method]
    level = np.array([100 * float(r["level"]) for r in mine])
    for ax, name, factor in ((left, "coverage", 100), (right, "width", 1)):
        value, low, high = [factor * np.array([float(r[name + end]) for r in mine]) for end in ("", "_low", "_high")]
        ax.errorbar(level + offset, value, [value - low, high - value], color=colors[method], marker="o", ms=7, lw=2,
                    elinewidth=1.2, label=names[method])
left.set(xlim=(45, 95), ylim=(0, 100))
left.set_title("How often is the true ratio inside? (%)", loc="left", color=INK, fontsize=11)
right.set(xlim=(45, 95), ylim=(0, None))
right.set_title("Width of the interval (GABA/NAA, median)", loc="left", color=INK, fontsize=11)
for ax in (left, right):
    clean(ax)
    ax.set_xticks([50, 80, 90])
    ax.set_xlabel("what the interval promises (%)", color=GRAY)
left.legend(frameon=False, labelcolor=INK, loc="upper left", fontsize=9)
fig.savefig("figures/coverage.png", **SAVE)

# Figure 2: every estimate with its 90 % interval (method B)
with open("results/intervals.csv") as file:
    all_rows = [r for r in csv.DictReader(file) if r["method"] == "B" and float(r["level"]) == 0.9]
experiments = list(dict.fromkeys(r["series"].rstrip("abcd") for r in all_rows))
fig, axes = plt.subplots(3, 4, figsize=(11, 8.2), sharex=True, sharey=True, layout="constrained")
for ax, e in zip(axes.flat, experiments):
    mine = [r for r in all_rows if r["series"].rstrip("abcd") == e]
    truth, low, high, hit = [np.array([float(r[k]) for r in mine]) for k in ("truth", "low", "high", "hit")]
    ax.plot([0, 1.3], [0, 1.3], color=LIGHT, lw=1, zorder=0)  # estimate = truth
    for inside, color in ((1, BLUE), (0, GRAY)):
        s = hit == inside
        ax.errorbar(truth[s], (low + high)[s] / 2, (high - low)[s] / 2, color=color, ls="", marker="o", ms=4, lw=1)
    gaba = truth > 0
    ax.set_title(f"{e}: {int(hit[gaba].sum())} of {gaba.sum()} inside", loc="left", color=INK, fontsize=10)
    clean(ax)
last = axes.flat[-1]
last.axis("off")
for y, color, text in ((0.8, BLUE, "90 % interval contains\nthe true ratio"), (0.55, GRAY, "it does not")):
    last.errorbar([0.12], [y], [0.08], color=color, marker="o", ms=4, lw=1, transform=last.transAxes)
    last.text(0.24, y, text, transform=last.transAxes, va="center", color=INK, fontsize=9)
last.plot([0.04, 0.2], [0.26, 0.38], color=LIGHT, lw=1, transform=last.transAxes)
last.text(0.24, 0.32, "estimate = truth", transform=last.transAxes, va="center", color=INK, fontsize=9)
last.text(0.02, 0.08, "Method B: least squares,\nnoise from the misfit", transform=last.transAxes, va="center", color=GRAY, fontsize=9)
fig.supxlabel("true GABA/NAA", color=GRAY, fontsize=10)
fig.supylabel("estimated GABA/NAA", color=GRAY, fontsize=10)
fig.savefig("figures/estimates.png", **SAVE)
print("-> figures/coverage.png, figures/estimates.png")
