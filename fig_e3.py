"""Stage 1, figure: one E3 sample with GABA. Data, fit and difference, OFF and ON.

Run: python fig_e3.py   (makes figures/e3_fit.png)
"""
from pathlib import Path

import matplotlib
import numpy as np

import mrs_model as m

matplotlib.rcdefaults()  # do not let the settings of one computer change the figure
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TINT, INK, GRAY = "#257de0", "#cce3fd", "#191919", "#666666"
SAMPLE = "GABA05_NAA_15mM_Cr_8mM_Glu_12mM_Gln_3mM"

d = m.prepare(*m.load("E3", SAMPLE))
x = m.fit(d)
factor = m.noise_from_misfit(x, d)
R, sd = m.ratio(x, m.covariance(x, d))
wide = m.ratio(x, m.covariance(x, d, factor))[1]
print(f"R = {R:.3f}, error bar {sd:.3f} (noise from the empty part), {wide:.3f} (noise from the misfit)")
print(f"misfit / noise = {factor:.2f}")

fitted = np.asarray(m.model(x, d))
baseline = ((d["Y"] - fitted) @ d["smooth"]) @ d["smooth"].T
only_gaba = x.copy()
only_gaba[[0, 2, 3, 4, 5]] = 0
gaba = np.asarray(m.model(only_gaba, d))
turn = np.exp(-1j * x[m.PHASE])[:, None]  # turn every signal upright
data, total, gaba, baseline = [(z * turn).real for z in (d["Y"], fitted + baseline, gaba, baseline)]

fig, axes = plt.subplots(3, 2, figsize=(10, 7.4), sharex=True, height_ratios=[1.1, 1.6, 0.7],
                         layout="constrained")
for e, name in enumerate(("OFF", "ON")):
    top, zoom, rest = axes[:, e]
    top.plot(d["ppm"], data[e], color=INK, lw=1)
    top.plot(d["ppm"], total[e], color=BLUE, lw=1)
    top.set_title(name, color=INK, fontsize=12, loc="left")
    top.set_ylim(-0.08, 1.08)
    for ppm, text, side in (((2.01, "NAA", -1), (3.03, "Cr", 1), (3.91, "Cr", 1)) if e == 0 else
                            ((3.03, "Cr", 1), (3.91, "Cr", 1))):
        height = data[e][np.abs(d["ppm"] - ppm) < 0.03].max()
        top.annotate(text, (ppm, height), xytext=(8 * side, -2), textcoords="offset points",
                     color=GRAY, fontsize=9, ha="left" if side > 0 else "right")
    zoom.fill_between(d["ppm"], baseline[e], baseline[e] + gaba[e], color=TINT, lw=0,
                      label="GABA part of the fit")
    zoom.plot(d["ppm"], data[e], color=INK, lw=0.9, label="data")
    zoom.plot(d["ppm"], total[e], color=BLUE, lw=1.4, label="fit")
    zoom.set_ylim(-0.09, 0.2)
    rest.axhspan(-2 * d["noise"], 2 * d["noise"], color="#f2f2f2", lw=0)
    rest.plot(d["ppm"], data[e] - total[e], color=INK, lw=0.8)
    rest.set_ylim(-0.09, 0.09)
    rest.set_xlabel("chemical shift (ppm)", color=GRAY)
axes[0, 0].set_ylabel("signal\n(NAA in OFF = 1)", color=GRAY)
axes[1, 0].set_ylabel("the same, enlarged", color=GRAY)
axes[2, 0].set_ylabel("data − fit", color=GRAY)
axes[1, 1].legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
axes[2, 1].annotate("gray: ±2 sd of the noise", (4.15, 0.065), color=GRAY, fontsize=8.5)
for ax in axes.flat:
    ax.set_xlim(4.2, 1.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=GRAY, labelsize=9)
fig.suptitle("Experiment E3, sample with 5 mM GABA and 15 mM NAA: one fit of OFF and ON together",
             color=INK, fontsize=12.5, x=0.01, ha="left")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/e3_fit.png", dpi=160, metadata={"Software": None})
