"""Is the noise white? How big is it at the start and at the end of each signal?

Run: python fig_noise.py   (makes figures/noise_in_time.png)
Only the empty part of each spectrum (below 0.5 ppm and above 7.5 ppm) goes back to time.
White noise is equally big at all times. In E14 it shrinks like exp(-2.5 t): the export was
multiplied by a filter. mrs_model.load() undoes this filter.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

import mrs_model as m

matplotlib.rcdefaults()
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, GRAY, LIGHT = "#257de0", "#191919", "#666666", "#b5b5b5"
SLICES = 16


def noise_in_time(series):
    """Middle of each time slice, and the noise in it (all samples, OFF and ON together)."""
    power = 0
    samples = json.loads((m.DATA / "spectra" / series / "info.json").read_text())["concentrations"]
    for sample in samples:
        y, t, f0 = m.load(series, sample)
        ppm = m.CENTRE + np.fft.fftfreq(len(t), t[1]) / f0
        empty = (ppm < 0.5) | (ppm > 7.5)
        power = power + (np.abs(np.fft.ifft(np.fft.fft(y, axis=1) * empty, axis=1)) ** 2).sum(0)
    parts = np.array_split(np.arange(len(t)), SLICES)
    # The median is not disturbed by a few points with signal
    return np.array([t[p].mean() for p in parts]), np.array([np.sqrt(np.median(power[p])) for p in parts])


m.FILTER = {}  # look at the files as they are
curves = {s: noise_in_time(s) for s in ("E1", "E3", "E4a", "E4b", "E8", "E11", "E16", "E14")}
time, noise = curves["E14"]
inner = slice(1, -1)  # the first and the last slice feel the edges of the cut
late = (time > 0.3) & (time < 0.97)  # early slices still hold some signal
rate, start = np.polyfit(time[late], np.log(noise[late]), 1)
print(f"E14: noise ~ exp({rate:.2f} t) after 0.3 s, largest distance from this line "
      f"{100 * np.abs(np.log(noise[late]) - rate * time[late] - start).max():.0f} %")
for s, (t, n) in curves.items():
    print(f"{s:4s} noise at the end / at the start: {n[-4:-1].mean() / n[2:5].mean():.2f}")

fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
for s, (t, n) in curves.items():
    ax.semilogy(t[inner], n[inner] / n[2:5].mean(), color=BLUE if s == "E14" else LIGHT, lw=2 if s == "E14" else 1.3)
ax.semilogy(time[inner], np.exp(rate * time[inner] + start) / noise[2:5].mean(), color=INK, lw=1, ls=(0, (4, 3)))
ax.annotate(f"E14, and the line exp({rate:.2f} t)", (0.62, 0.33), color=INK, fontsize=10, ha="right")
ax.annotate("seven other series: flat, so white noise", (0.62, 1.22), color=INK, fontsize=10)
ax.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
ax.minorticks_off()
ax.set_ylim(0.13, 2)
ax.set_xlabel("time after the echo (s)", color=GRAY)
ax.set_ylabel("size of the noise (start = 1)", color=GRAY)
ax.set_title("The noise of E14 shrinks with time: a filter was applied", color=INK, fontsize=12, loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#cccccc")
ax.tick_params(colors=GRAY, labelsize=9)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/noise_in_time.png", dpi=160, metadata={"Software": None})
