"""Fit every spectrum of the main and extra set with least squares.

Written by Claude.
Run: python fit_all.py              the model of PREREG.md -> results/fits.csv
     python fit_all.py <variant>    one thing changed      -> results/fits_<variant>.csv
Takes about three minutes. The table holds no true content: nothing in this step uses it.
"""
import csv
import sys
from pathlib import Path

from parallel import run

import numpy as np

import mrs_model as m
from samples import EXTRA, MAIN, list_samples

VARIANTS = {
    "": {},
    "no_shifts": {"spread_shift": 0.01},  # every signal exactly at its simulated place
    "knots_0.24": {"knots": 0.24},  # a more flexible baseline
    "knots_0.8": {"knots": 0.8},  # a stiffer baseline
}
HEADER = "experiment series sample R sd_empty sd_misfit misfit_over_noise snr".split() + [f"x{i}" for i in range(m.N)]


def one(job):
    """Fit one spectrum. Returns one line of the table."""
    experiment, series, sample, options = job
    d = m.prepare(*m.load(series, sample), **options)
    x = m.fit(d)
    factor = m.noise_from_misfit(x, d)
    R, sd_empty = m.ratio(x, m.covariance(x, d))
    R, sd_misfit = m.ratio(x, m.covariance(x, d, factor))
    return [experiment, series, sample] + [f"{v:.6g}" for v in (R, sd_empty, sd_misfit, factor, 1 / d["noise"], *x)]


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = run(one, [(*s, VARIANTS[variant]) for s in list_samples(MAIN | EXTRA)])
    path = Path("results") / f"fits{'_' * bool(variant)}{variant}.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"{len(rows)} spectra -> {path}, misfit / noise (median) {np.median([float(r[6]) for r in rows]):.2f}")
