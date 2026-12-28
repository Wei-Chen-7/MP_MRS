"""Exercise 4 by hand: a spectrum only gives rho = G R. How well do we know R? solutions.md explains it in Chinese.

    one spectrum says rho = 0.30 +- 0.02,  other experiments say G = 0.8 within 15 %,  and R = rho / G

Written by Claude. Run: python exercises/gain_by_hand.py   (3 seconds) -> exercises/gain_by_hand.png
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rho, noise, G, spread = 0.30, 0.02, 0.8, 0.15
R = rho / G
rng = np.random.default_rng(0)
many_rho = rng.normal(rho, noise, 1_000_000)  # what the spectrum says
many_G = G * np.exp(rng.normal(0, spread, 1_000_000))  # what the other experiments say

# ln R = ln rho - ln G, so the relative errors add like the two short sides of a right triangle
print("width of the 90 % interval     by hand   from a million draws")
for name, short, long, draws in (("gain known exactly", noise / rho, 0, many_rho / G),
                                 ("gain uncertain", noise / rho, spread, many_rho / many_G),
                                 ("gain uncertain, no noise", 0, spread, rho / many_G)):
    print(f"{name:30s} {2 * 1.645 * R * np.hypot(short, long):.3f}     {np.ptp(np.percentile(draws, [5, 95])):.3f}")

INK, GRAY, LIGHT, BLUE = "#191919", "#666666", "#b5b5b5", "#257de0"
matplotlib.rcdefaults()
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": LIGHT, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")

x = np.linspace(0.5, 1.4, 200)
ax = axes[0]
ax.plot(x, rho / x, color=BLUE, lw=2)
for gain in (0.75, 1.0):
    ax.plot(gain, rho / gain, "o", color=INK, ms=7)
    ax.annotate(f"G = {gain:.2f}, R = {rho / gain:.2f}", (gain, rho / gain), xytext=(9, 5), textcoords="offset points")
ax.text(0.53, 0.215, "the same spectrum\neverywhere on this line", color=GRAY, fontsize=9)
ax.set(title="1  One spectrum gives only G times R")

ax, some = axes[1], slice(0, 1200)
ax.plot(many_G[some], (many_rho / many_G)[some], "o", color=LIGHT, ms=3, mew=0)
ax.plot(many_G[some], (rho / many_G)[some], "o", color=BLUE, ms=2.5, mew=0)
for where, draws, color in ((1.28, many_rho / many_G, LIGHT), (1.33, rho / many_G, BLUE)):
    ax.plot([where, where], np.percentile(draws, [5, 95]), color=color, lw=5, solid_capstyle="butt")
ax.text(1.38, 0.505, "90 % of R:\n0.20 and 0.19 wide", ha="right", fontsize=9)
ax.text(0.53, 0.215, "gray: with noise\nblue: no noise at all", color=GRAY, fontsize=9)
ax.set(title="2  Other experiments say where G is")
for ax in axes[:2]:
    ax.set(xlabel="gain G", ylabel="true ratio R", xlim=(0.5, 1.4), ylim=(0.2, 0.6))

ax, a, b = axes[2], 100 * spread, 100 * noise / rho
ax.plot([0, a, a], [0, 0, b], color=GRAY, lw=2)
ax.plot([0, a], [0, b], color=BLUE, lw=2)
ax.text(a / 2, -0.5, f"gain: {a:.0f} %", ha="center", va="top")
ax.text(a + 0.4, b / 2, f"noise:\n{b:.0f} %", va="center")
ax.text(a / 2 - 0.6, b / 2 + 0.5, f"error of R: {np.hypot(a, b):.0f} %", ha="right")
ax.set(title="3  The errors add like a triangle")
ax.margins(0.2, 0.2)
ax.set_aspect("equal", adjustable="datalim")  # the same scale for both sides
ax.axis("off")

figure.savefig(Path(__file__).parent / "gain_by_hand.png", dpi=160, metadata={"Software": None})
print("-> exercises/gain_by_hand.png")
