"""Stage 3, check: does NUTS work on simulated spectra?

Written by Claude. Run: python check_nuts.py [number of spectra]   (200 take about 70 minutes)
The same simulated spectra as in check_simulated.py. The check passes if R-hat is below 1.01 for every
spectrum, and if the 90 % interval contains the truth in 86 to 94 % of them.
"""
import csv
import sys

from parallel import run_and_save

import numpy as np

import mrs_model as m
from check_simulated import real_fits, simulated_spectrum
from coverage import LEVELS
from fit_nuts import careful_sample
from intervals import around


def one(job):
    """Simulate one spectrum. Returns the truth, least squares, NUTS, and the ends of the NUTS intervals."""
    seed, series, sample, x = job
    truth, d = simulated_spectrum(seed, series, sample, x)
    x = m.fit(d)
    R, sd = m.ratio(x, m.covariance(x, d, m.noise_from_misfit(x, d)))
    ratio, numbers = careful_sample(d, x, seed)
    ends = [float(np.percentile(ratio, 50 * (1 + side * level))) for level in LEVELS for side in (-1, 1)]
    return [seed, series, sample, float(truth), float(R), float(sd), *numbers, *ends]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    real = real_fits()
    pick = np.random.default_rng(1).integers(len(real), size=1000)[:n]
    header = "seed series sample truth R sd mean sd_nuts rhat effective diverging draws".split()
    header += [f"{end}{100 * level:.0f}" for level in LEVELS for end in ("low", "high")]
    run_and_save(one, [(seed, *real[k]) for seed, k in enumerate(pick)], "results/check_nuts.csv", header)
    with open("results/check_nuts.csv") as file:
        rows = list(csv.DictReader(file))
    get = lambda name: np.array([float(r[name]) for r in rows])
    truth, passed = get("truth"), get("rhat").max() < 1.01
    print(f"{len(rows)} simulated spectra, largest R-hat {get('rhat').max():.4f}, divergences {get('diverging').sum():.0f}")
    for level in LEVELS:
        low, high = get(f"low{100 * level:.0f}"), get(f"high{100 * level:.0f}")
        a, b = around(get("R"), get("sd"), level)
        inside, usual = np.mean((low <= truth) & (truth <= high)), np.mean((a <= truth) & (truth <= b))
        print(f"  {100 * level:.0f} % interval contains the truth: NUTS {100 * inside:.1f} % (width {np.median(high - low):.3f}), "
              f"least squares {100 * usual:.1f} % (width {np.median(b - a):.3f})")
    print("check", "passed" if passed and 0.86 <= inside <= 0.94 else "FAILED")
