"""One small picture for each exercise. solutions.md explains them in Chinese.

Written by Claude. Run: python exercises/fig_solutions.py   (about 10 seconds) -> exercises/solutions.png
"""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import least_squares

from solutions import my_coverage, my_draws, my_fisher

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GRAY, LIGHT, BLUE = "#191919", "#666666", "#b5b5b5", "#257de0"
matplotlib.rcdefaults()
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": LIGHT, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
figure, axes = plt.subplots(3, 2, figsize=(9.5, 11.5), layout="constrained")
rng = np.random.default_rng(0)

# Exercise 1: a = 2, T2 = 0.1 s, df = 5 Hz, phi = 0, and b = 1
t = np.linspace(0, 0.5, 2000)
s = 2 * np.exp(-t / 0.1 + 2j * np.pi * 5 * t)
points = {0: ("t = 0:  2", (-7, -15), "right"), 0.05: ("0.05 s:  1.21 i", (8, 9), "left"), 0.1: ("0.1 s:  -0.74", (-7, -15), "right")}
left, right = axes[0]
left.plot(s.real, s.imag, color=BLUE, lw=1.8)
left.axhline(0, color=LIGHT, lw=0.8, zorder=0)
left.axvline(0, color=LIGHT, lw=0.8, zorder=0)
right.plot(t, s.real, color=BLUE, lw=1.8)
right.plot(t, 2 * np.exp(-t / 0.1), color=GRAY, lw=1, ls="--")
right.axhline(0, color=LIGHT, lw=0.8, zorder=0)
right.annotate("only the decay", (0.09, 2 * np.exp(-0.9)), xytext=(8, 6), textcoords="offset points", color=GRAY)
for when, (text, shift, side) in points.items():
    z = 2 * np.exp(-when / 0.1 + 2j * np.pi * 5 * when)
    left.plot(z.real, z.imag, "o", color=INK, ms=6)
    right.plot(when, z.real, "o", color=INK, ms=6)
    left.annotate(text, (z.real, z.imag), xytext=shift, textcoords="offset points", ha=side)
left.set(title="1  The signal turns and shrinks", xlabel="real part", ylabel="imaginary part", xlim=(-2, 2.3), ylim=(-0.8, 1.8))
left.set_aspect("equal")
right.set(title="1  The same signal over time", xlabel="time (s)", ylabel="real part")

# Exercise 2: 1000 noisy signals, each one fitted, against the ellipse that the Fisher matrix promises
t, sigma, true = 0.0008 * np.arange(2048), 0.3, np.array([1.0, 2.0, 5.0, 0.3])
def line(p): return p[0] * np.exp(-np.pi * p[1] * t + 1j * (2 * np.pi * p[2] * t + p[3]))
def rest(p, data): return np.concatenate([(data - line(p)).real, (data - line(p)).imag])
fits = np.array([least_squares(rest, true, args=[line(true) + rng.normal(0, sigma, t.size) + 1j * rng.normal(0, sigma, t.size)]).x
                 for _ in range(1000)])
promised = np.linalg.inv(my_fisher(*true, t, sigma))[:2, :2]
off = fits[:, :2] - true[:2]
size = np.sum(off @ np.linalg.inv(promised) * off, axis=1)  # squared distance from the truth, in error bars
circle = np.array([np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200))])
ellipse = true[:2, None] + np.sqrt(-2 * np.log(0.1)) * np.linalg.cholesky(promised) @ circle  # 90 % of a normal cloud
ax = axes[1, 0]
ax.plot(fits[:, 0], fits[:, 1], "o", color=LIGHT, ms=3, mew=0)
ax.plot(*ellipse, color=BLUE, lw=2)
ax.set(title="2  The Fisher matrix knows how the fits will scatter", xlabel="fitted height a", ylabel="fitted width w (Hz)")
ax.text(0.03, 0.96, f"dots: 1000 noisy signals, fitted\nline: 90 % ellipse from the Fisher matrix\n{100 * np.mean(size < -2 * np.log(0.1)):.0f} % of the dots are inside",
        transform=ax.transAxes, va="top", color=INK, fontsize=9)

# Exercise 3: how much does a counted coverage jump?
ax, n = axes[1, 1], 20000
alone = rng.normal(size=(n, 143))
shared = 0.8 * np.repeat(rng.normal(size=(n, 11)), 13, axis=1) + 0.6 * rng.normal(size=(n, 143))
bins = (np.arange(98, 145) - 0.5) / 143 * 100
for error, color, text, where in ((shared, LIGHT, "11 experiments,\n13 spectra each,\nwith a shared error", (72, 0.055)), (alone, BLUE, "143 spectra\non their own", (71, 0.125))):
    counted = np.array([my_coverage(e - 1.645, e + 1.645, 0) for e in error]) * 100
    ax.hist(counted, bins, density=True, histtype="stepfilled" if color == LIGHT else "step", color=color, lw=2)
    ax.annotate(f"{text}\n90 +- {counted.std():.1f} %", where, color=INK, fontsize=9)
ax.set(title="3  Honest 90 % bars, counted 20,000 times", xlabel="counted coverage (%)", yticks=[], xlim=(70, 101))
ax.spines["left"].set_visible(False)

# Exercise 4: the spectrum says rho = 0.30 +- 0.02. What may we say about R?
ax, n = axes[2, 0], 1_000_000
rho, gain = rng.normal(0.30, 0.02, n), np.exp(rng.normal(np.log(0.8), 0.15, n))
for draws, color, style, text, where in ((my_draws(rho, 0.8), LIGHT, "-", "gain known", (0.405, 13)), (my_draws(rho, gain), BLUE, "-", "gain uncertain", (0.455, 3.4)),
                                         (my_draws(0.30, gain), INK, "--", "no noise at all,\ngain uncertain", (0.425, 6.5))):
    height, edge = np.histogram(draws, 140, (0.15, 0.7), density=True)
    ax.plot((edge[1:] + edge[:-1]) / 2, height, color=color, ls=style, lw=2 if style == "-" else 1.2)
    ax.annotate(f"{text}: {np.ptp(np.percentile(draws, [5, 95])):.2f} wide", where, color=INK, fontsize=9)
ax.set(title="4  A better spectrum does not help against the gain", xlabel="R = rho / gain", yticks=[], xlim=(0.2, 0.7))
ax.spines["left"].set_visible(False)

# Exercise 5: add up the weights of K other experiments
ax = axes[2, 1]
for K, color, text, where in ((7, GRAY, "7 others: stops at 0.875,\nthe interval is infinite", (0.3, 0.68)), (9, BLUE, "9 others: reaches 0.9", (7.3, 0.55))):
    ax.step(np.arange(K + 1), np.arange(K + 1) / (K + 1), where="post", color=color, lw=2)
    ax.plot(K, K / (K + 1), "o", color=color, ms=7)
    ax.annotate(text, where, color=color if color == BLUE else INK, fontsize=9)
ax.axhline(0.9, color=INK, lw=1, ls="--", zorder=0)
ax.annotate("90 %", (0, 0.9), xytext=(0, 4), textcoords="offset points", color=GRAY)
ax.set(title="5  The weights must reach 90 %", xlabel="other experiments, from the smallest score to the largest", ylabel="weights added up",
       xlim=(0, 11.5), ylim=(0, 1.04), xticks=range(0, 11))

figure.savefig(Path(__file__).parent / "solutions.png", dpi=160, metadata={"Software": None})
print("-> exercises/solutions.png")
