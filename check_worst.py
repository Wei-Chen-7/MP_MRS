"""Stage 3, check: can we trust the NUTS runs with the most divergences?

Written by Claude, after the NUTS run on the real spectra.
Run: python check_worst.py   (about 30 minutes) -> results/check_worst.csv
A divergence is a step where the sampler got lost, so it may have missed a corner of the posterior. We take
the ten spectra with the largest share of such steps and sample them again: smaller steps, a longer warm-up,
other random numbers and at least 8000 effective draws, so that the second run is the sharper one.
The check passes if no end of a 90 % interval moves by 5 % of its width.
(The other sign of trouble is a small number of effective draws. For that fit_nuts.py takes longer chains.)
"""
import csv

from parallel import run_and_save

import numpy as np
from numpyro.infer import MCMC, NUTS

import mrs_model as m
from fit_nuts import draw_until_enough, posterior

HEADER = ("series sample divergences divergences_again effective effective_again rhat_again "
          "low high low_again high_again").split()


def one(job):
    """Sample one spectrum again. row: its line in results/nuts.csv, fit: its line in results/fits.csv."""
    seed, row, fit = job
    d = m.prepare(*m.load(fit["series"], fit["sample"]))
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    noise = m.noise_from_misfit(x, d)
    mcmc = MCMC(NUTS(posterior, target_accept_prob=0.99), num_warmup=1000, num_samples=1000, num_chains=4,
                chain_method="vectorized", progress_bar=False, jit_model_args=True)
    ratio, (rhat, effective, again, _) = draw_until_enough(
        mcmc, "ratio", 1000 + seed, d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise, enough=8000)
    old = np.array([float(row[f"q{k}"]) for k in range(100)])
    return [fit["series"], fit["sample"], int(row["diverging"]), again,
            float(row["effective"]), effective, rhat,
            *map(float, np.percentile(old, [5, 95], method="hazen")), *map(float, np.percentile(ratio, [5, 95]))]


if __name__ == "__main__":
    with open("results/nuts.csv") as file:
        rows = list(csv.DictReader(file))
    with open("results/fits.csv") as file:
        fits = list(csv.DictReader(file))
    worst = sorted(range(len(rows)), key=lambda k: -int(rows[k]["diverging"]) / int(rows[k]["draws"]))[:10]
    run_and_save(one, [(k, rows[k], fits[k]) for k in worst], "results/check_worst.csv", HEADER)
    with open("results/check_worst.csv") as file:
        found = [[*r.values()] for r in csv.DictReader(file)]
    passed = True
    print("series sample            divergences, again   effective draws, again   R-hat    interval           again              largest move / width")
    for series, sample, before, again, *numbers in found:
        few, many, rhat, low, high, low2, high2 = map(float, numbers)
        move = max(abs(low - low2), abs(high - high2)) / (high - low)
        passed &= move < 0.05 and rhat < 1.01
        print(f"{series:6s} {sample[:15]:16s}  {before:>5s} {again:>8s}        {few:8.0f} {many:8.0f}         {rhat:.4f}   {low:+.3f} to {high:+.3f}   "
              f"{low2:+.3f} to {high2:+.3f}   {move:.3f}")
    print("check", "passed" if passed else "FAILED")
