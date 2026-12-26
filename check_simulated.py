"""Stage 2, check (a): does the usual error bar work on simulated spectra?

Written by Claude. Run: python check_simulated.py [number of spectra]   (1000 take about 15 minutes)
-> results/check_simulated.csv
Each simulated spectrum copies a real one: its time axis, its noise, and from results/fits.csv its
line width, shift, phase and amplitudes. The rest is drawn by chance: the GABA content, the small
differences in width and place (from the soft limits of the fit), a smooth baseline, the noise.
The check passes if the 90 % interval contains the truth in 86 to 94 % of the spectra.
"""
import csv
import sys

from parallel import run_and_save

import numpy as np
from scipy.stats import norm

import mrs_model as m
from check_model import simulate

LEVELS = (0.5, 0.8, 0.9)


def real_fits():
    """Series, sample and fitted parameters of every real spectrum."""
    with open("results/fits.csv") as file:
        return [(r["series"], r["sample"], [float(r[f"x{i}"]) for i in range(m.N)]) for r in csv.DictReader(file)]


def simulated_spectrum(seed, series, sample, x):
    """The true R and a simulated spectrum that looks like this real one."""
    rng = np.random.default_rng([2026, seed])
    truth = np.array(x)
    truth[1] = rng.uniform(0, 0.8) * truth[0]  # R between 0 and 0.8
    truth[m.RATIO] = rng.normal(0, m.SPREAD_WIDTH, 5)
    truth[m.OWN] = rng.normal(0, m.SPREAD_SHIFT, 5)
    return truth[1] / truth[0], simulate(truth, m.prepare(*m.load(series, sample)), rng)


def one(job):
    """Simulate and fit one spectrum. Returns one line of the table."""
    seed, series, sample, _ = job
    truth, d = simulated_spectrum(*job)
    x = m.fit(d)
    R, narrow = m.ratio(x, m.covariance(x, d))
    R, wide = m.ratio(x, m.covariance(x, d, m.noise_from_misfit(x, d)))
    return [seed, series, sample, *map(float, (truth, R, narrow, wide))]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    real = real_fits()
    pick = np.random.default_rng(1).integers(len(real), size=n)
    run_and_save(one, [(seed, *real[k]) for seed, k in enumerate(pick)], "results/check_simulated.csv",
                 "seed series sample truth R sd_empty sd_misfit".split())
    with open("results/check_simulated.csv") as file:
        rows = list(csv.DictReader(file))
    truth, R, narrow, wide = np.array([[float(r[k]) for k in ("truth", "R", "sd_empty", "sd_misfit")] for r in rows]).T
    print(f"{n} simulated spectra. Share of intervals with the truth inside "
          f"(sampling error at 90 %: +-{100 * np.sqrt(0.09 / n):.1f} points)")
    passed = True
    for name, sd in (("noise from the empty part", narrow), ("noise from the misfit", wide)):
        inside = [np.mean(np.abs(R - truth) < norm.ppf((1 + level) / 2) * sd) for level in LEVELS]
        print(f"  {name:26s}" + "".join(f"  {100 * a:.0f} %: {100 * b:5.1f} %" for a, b in zip(LEVELS, inside)))
        passed &= 0.86 <= inside[-1] <= 0.94
    print(f"  mean error of R {np.mean(R - truth):+.4f}, mean error bar {narrow.mean():.4f}")
    print("check (a)", "passed" if passed else "FAILED")
