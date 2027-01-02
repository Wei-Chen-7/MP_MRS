"""Exercise 5 by hand: how many experiments do we need before we may promise 90 %? solutions.md explains it in Chinese.

    K known scores and a new one, all of the same kind: the new one takes each of the K + 1 places equally often

Written by Claude. Run: python exercises/how_many_by_hand.py   (5 seconds) -> exercises/how_many_by_hand.png
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, GRAY, LIGHT, BLUE = "#191919", "#666666", "#b5b5b5", "#257de0"
matplotlib.rcdefaults()
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": LIGHT, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")

# 1. On seven days the bus was so many minutes late. Where will tomorrow be?
late, end = np.array([1, 3, 5, 8, 10, 12, 16]), 23
ax = axes[0]
ax.fill_between([late[-1], end], 0, 0.7, color=BLUE, alpha=0.18, lw=0)
ax.vlines(late, 0, 0.7, color=LIGHT, lw=1)
ax.plot(late, np.zeros(7), "o", color=INK, ms=7, clip_on=False, zorder=3)
for low, high in zip([-1, *late], [*late, end]):
    ax.text((low + high) / 2, 0.35, "1/8", ha="center", va="center", fontsize=9)
ax.text(-1, 0.76, "each place has\nthe same chance", color=GRAY, fontsize=9)
ax.text(end, 0.76, "worse than all 7:\n12.5 %, more than 10 %", ha="right", fontsize=9)
ax.set(title="1  Seven known days: 8 places for tomorrow", xlabel="minutes late", xlim=(-1, end), ylim=(0, 1), yticks=[], xticks=range(0, 21, 5))
ax.spines["left"].set_visible(False)

# 2. Count it: how often is the new one worse than all K others, or than all but one?
rng = np.random.default_rng(0)
counts = np.array([2, 3, 5, 7, 9, 12, 15, 19, 24])
ax, line = axes[1], np.linspace(1.5, 25, 200)
ax.axhline(10, color=INK, lw=1, ls="--", zorder=0)
for allowed, color, text, where in ((0, BLUE, "worse than all of them", (1.7, 3)), (1, GRAY, "worse than all but one", (8.5, 24))):
    found = []
    for K in counts:
        scores = rng.exponential(size=(200_000, K + 1))  # column 0 is the new one. Any other kind of numbers gives the same
        found.append(100 * np.mean(np.sum(scores[:, 1:] > scores[:, :1], axis=1) <= allowed))
    ax.plot(line, 100 * (allowed + 1) / (line + 1), color=color, lw=2)
    ax.plot(counts, found, "o", color=color, ms=5)
    ax.text(*where, text, fontsize=9)
    enough = 9 + 10 * allowed  # (K - allowed) / (K + 1) = 0.9
    ax.plot(enough, 10, "o", color=INK, ms=8)
    ax.annotate(f"{enough} others", (enough, 10), xytext=(4, 7), textcoords="offset points")
    print(f"new one worse than all but {allowed} of K = {enough} others: {100 * (allowed + 1) / (enough + 1):.1f} % by hand, {found[list(counts).index(enough)]:.1f} % counted")
ax.set(title="2  How often is the new one so bad?", xlabel="K, the number of other experiments", ylabel="chance (%)", xlim=(1, 25), ylim=(0, 60))

# 3. Our own scores (how many error bars was the truth away?) when E1 is the new experiment
with open(HERE.parent / "results/intervals.csv") as file:
    truth = {(r["series"], r["sample"]): float(r["truth"]) for r in csv.DictReader(file)}
with open(HERE.parent / "results/fits.csv") as file:
    others = [(abs(truth[r["series"], r["sample"]] - float(r["R"])) / float(r["sd_misfit"]), r["experiment"]) for r in csv.DictReader(file)
              if r["experiment"] != "E1" and truth[r["series"], r["sample"]] > 0]
others.sort()  # from the smallest to the largest score
names = [name for _, name in others]
K = len(set(names))
weights = np.cumsum([1 / (K + 1) / names.count(name) for name in names])  # an experiment has 1 / (K + 1), its spectra share it
first = int(np.argmax(weights >= 0.9))
stretch, source = others[first]
print(f"our data, E1 is the new one: K = {K}, all weights together {weights[-1]:.3f}, stretch {stretch:.1f} from {source}, {len(others) - 1 - first} score is larger")
print(f"the usual bar, 1.645, reaches only {weights[np.searchsorted([score for score, _ in others], 1.645) - 1]:.2f}")
ax = axes[2]
ax.step([score for score, _ in others], weights, where="post", color=BLUE, lw=2)
ax.axhline(0.9, color=INK, lw=1, ls="--", zorder=0)
ax.axvline(1.645, color=GRAY, lw=1, zorder=0)
ax.plot(stretch, weights[first], "o", color=INK, ms=7)
ax.annotate(f"{stretch:.1f}, a spectrum\nof {source}", (stretch, weights[first]), xytext=(14.8, 0.62), ha="right", fontsize=9, arrowprops={"arrowstyle": "-", "color": LIGHT})
ax.text(1.9, 0.02, "1.645: the usual bar", color=GRAY, fontsize=9)
ax.text(0.2, 0.915, "90 %", color=GRAY, fontsize=9)
ax.set(title=f"3  Our scores: the other {K} experiments", xlabel="score: how many error bars away is the truth?", ylabel="weights added up", xlim=(0, 15), ylim=(0, 1))

figure.savefig(HERE / "how_many_by_hand.png", dpi=160, metadata={"Software": None})
print("-> exercises/how_many_by_hand.png")
