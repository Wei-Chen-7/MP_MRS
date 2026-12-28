"""The Fisher matrix on the smallest example: three measured points, two unknowns. solutions.md explains it in Chinese.

    points = a (1, 2, 2) + c (1, 1, 1) + noise       a: the height that we want,  c: a flat background

Written by Claude. Run: python exercises/fisher_by_hand.py   (3 seconds) -> exercises/fisher_by_hand.png
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sigma = 0.3
slopes = np.array([[1, 2, 2],   # how far the three points move when a grows by 1
                   [1, 1, 1]])  # the same for c
F = slopes @ slopes.T / sigma**2  # each row times each row, summed over the points
known = 1 / np.sqrt(F[0, 0])  # error bar of a if we know c
unknown = np.sqrt(np.linalg.inv(F)[0, 0])  # error bar of a if we have to find c, too
print("F times sigma^2:", (slopes @ slopes.T).tolist())
print(f"error bar of a:          {known:.3f} if c is known, {unknown:.3f} if not")

# Test without the matrix: measure 100,000 times with a = 1 and c = 0.5, fit each time, look at the spread of a
points = np.array([1, 0.5]) @ slopes + np.random.default_rng(0).normal(0, sigma, (100_000, 3))
fit_known = np.linalg.lstsq(slopes[:1].T, (points - 0.5).T, rcond=None)[0][0]
fit_unknown = np.linalg.lstsq(slopes.T, points.T, rcond=None)[0][0]
print(f"spread of 100,000 fits:  {fit_known.std():.3f} if c is known, {fit_unknown.std():.3f} if not")

INK, GRAY, LIGHT, BLUE = "#191919", "#666666", "#b5b5b5", "#257de0"
matplotlib.rcdefaults()
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": LIGHT, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), layout="constrained")

for ax, turn, title in ((axes[0], (0.3, 0), "1  Turn a up by 0.3: easy to see"), (axes[1], (0.3, -0.5), "2  Turn c down by 0.5, too: hidden")):
    move = np.array(turn) @ slopes
    ax.axhspan(-sigma, sigma, color=LIGHT, alpha=0.35, lw=0)
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.bar([1, 2, 3], move, width=0.3, color=BLUE)
    for point, m in enumerate(move, 1):
        ax.annotate(f"{m:+.1f}", (point, m), xytext=(0, 4 if m > 0 else -13), textcoords="offset points", ha="center")
    ax.text(3.45, -0.28, "noise: ±0.3", color=GRAY, fontsize=9, ha="right")
    ax.text(3.45, -0.47, f"ln L falls by {np.sum(move**2) / (2 * sigma**2):.1f}", ha="right")
    ax.set(title=title, xlabel="measured point", ylabel="how far the point moves", xticks=[1, 2, 3], xlim=(0.4, 3.5), ylim=(-0.55, 0.8))

ax, step = axes[2], np.linspace(-0.65, 0.65, 400)
for bar, color, text, where in ((known, GRAY, "c is known", (0.24, -1.8)), (unknown, BLUE, "c is unknown\nand follows", (0.41, -0.42))):
    ax.plot(step, -((step / bar) ** 2) / 2, color=color, lw=2)
    ax.plot([-bar, bar], [-0.5, -0.5], "o", color=color, ms=6)
    ax.annotate(f"{text}: ±{bar:.2f}", where, fontsize=9)
ax.axhline(-0.5, color=INK, lw=1, ls="--", zorder=0)
ax.annotate("-1/2", (-0.65, -0.5), xytext=(2, 4), textcoords="offset points", color=GRAY, fontsize=9)
ax.set(title="3  How far until ln L falls by 1/2?", xlabel="how far we turn a", ylabel="ln L (best fit = 0)", xlim=(-0.65, 1.1), ylim=(-2, 0.1), xticks=(-0.5, 0, 0.5, 1))

figure.savefig(Path(__file__).parent / "fisher_by_hand.png", dpi=160, metadata={"Software": None})
print("-> exercises/fisher_by_hand.png")
