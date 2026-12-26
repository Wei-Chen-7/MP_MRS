"""Why do the error bars miss? The fit of a sample WITHOUT GABA, close to 3 ppm.

Written by Claude AFTER the first coverage was seen (see the end of PREREG.md). It only helps to
understand the result. Run: python fig_why.py   -> figures/why.png
Left: a bottle without GABA and without creatine. Middle: the next sample of the same experiment, now
with creatine. Its big line sits on the place of GABA. Right: another experiment without GABA, with creatine.
"""
import csv

import matplotlib
import numpy as np

import mrs_model as m
from intervals import around

matplotlib.rcdefaults()  # do not let the settings of one computer change the figure
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TINT, INK, GRAY, LIGHT = "#257de0", "#cce3fd", "#191919", "#666666", "#b5b5b5"
PANELS = [("E1", "GABA00_NAA_15mM_Cr_0mM", "E1: no GABA, no creatine"),
          ("E1", "GABA00_NAA_15mM_Cr_8mM", "E1: no GABA, with creatine"),
          ("E3", "GABA00_NAA_15mM_Cr_8mM_Glu_12mM_Gln_3mM", "E3: no GABA, with creatine")]
ON = 1

with open("results/fits.csv") as file:
    fits = {(r["series"], r["sample"]): r for r in csv.DictReader(file)}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, layout="constrained")
for ax, (series, sample, title) in zip(axes, PANELS):
    row = fits[series, sample]
    d = m.prepare(*m.load(series, sample))
    x = np.array([float(row[f"x{i}"]) for i in range(m.N)])
    only_gaba = x.copy()
    only_gaba[m.AMP] = 0
    only_gaba[1] = x[1]
    fitted, gaba = np.asarray(m.model(x, d)), np.asarray(m.model(only_gaba, d))
    smooth = ((d["Y"] - fitted) @ d["smooth"]) @ d["smooth"].T
    turn = np.exp(-1j * x[m.PHASE][ON])  # upright
    near = (d["ppm"] > 2.85) & (d["ppm"] < 3.2)
    data, fitted, gaba = [(y[ON] * turn).real[near] for y in (d["Y"] - smooth, fitted, gaba)]
    ax.fill_between(d["ppm"][near], 0, gaba, color=TINT, lw=0, label="GABA part of the fit")
    ax.plot(d["ppm"][near], gaba, color=BLUE, lw=1)
    ax.plot(d["ppm"][near], data, color=INK, lw=1.1, label="data (baseline taken away)")
    ax.plot(d["ppm"][near], fitted, color=BLUE, lw=2, label="fit")
    low, high = around(float(row["R"]), float(row["sd_misfit"]), 0.9)
    ax.set_title(f"{title}\nestimate {float(row['R']):+.3f}, 90 % interval {low:+.3f} to {high:+.3f}", loc="left",
                 color=INK, fontsize=10)
    ax.set(xlim=(3.2, 2.85), ylim=(-0.035, 0.085))
    ax.set_xlabel("chemical shift (ppm)", color=GRAY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LIGHT)
    ax.tick_params(colors=GRAY)
axes[0].set_ylabel("ON spectrum (NAA in OFF = 1)", color=GRAY)
axes[0].legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
fig.savefig("figures/why.png", dpi=160, metadata={"Software": None})
print("-> figures/why.png")
