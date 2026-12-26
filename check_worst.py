"""Stage 3, check: can we trust the NUTS runs that look worst?

Written by Claude, after the NUTS run on the real spectra.
Run: python check_worst.py   (about 15 minutes) -> results/check_worst.csv
Two signs of trouble: divergences (steps where the sampler got lost, so it may have missed a corner of the
posterior), and few effective draws (neighbouring draws are almost the same, for example because the chain
seldom jumps between two hills). We take the ten spectra with the most divergences and the five with the
fewest effective draws, and sample them again: smaller steps, longer chains, other random numbers. The check
passes if no end of a 90 % interval moves by 5 % of its width.
"""
import csv

from parallel import run

import jax
import numpy as np
from numpyro.diagnostics import effective_sample_size, gelman_rubin
from numpyro.infer import MCMC, NUTS

import mrs_model as m
from fit_nuts import posterior


def one(job):
    """Sample one spectrum again. row: its line in results/nuts.csv, fit: its line in results/fits.csv."""
    seed, row, fit = job
    d = m.prepare(*m.load(fit["series"], fit["sample"]))
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    noise = m.noise_from_misfit(x, d)
    mcmc = MCMC(NUTS(posterior, target_accept_prob=0.99), num_warmup=1000, num_samples=8000, num_chains=4,
                chain_method="vectorized", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(1000 + seed), d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise,
             extra_fields=("diverging",))
    ratio = np.asarray(mcmc.get_samples(group_by_chain=True)["ratio"])
    old = np.array([float(row[f"q{k}"]) for k in range(100)])
    return [fit["series"], fit["sample"], int(row["diverging"]), int(mcmc.get_extra_fields()["diverging"].sum()),
            float(row["effective"]), float(effective_sample_size(ratio)), float(gelman_rubin(ratio)), *map(float, np.percentile(old, [5, 95], method="hazen")),
            *map(float, np.percentile(ratio, [5, 95]))]


if __name__ == "__main__":
    with open("results/nuts.csv") as file:
        rows = list(csv.DictReader(file))
    with open("results/fits.csv") as file:
        fits = list(csv.DictReader(file))
    worst = sorted(range(len(rows)), key=lambda k: -int(rows[k]["diverging"]))[:10]
    worst += [k for k in sorted(range(len(rows)), key=lambda k: float(rows[k]["effective"]))[:5] if k not in worst]
    found = run(one, [(k, rows[k], fits[k]) for k in worst])
    with open("results/check_worst.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("series sample divergences divergences_again effective effective_again rhat_again "
                        "low high low_again high_again".split())
        writer.writerows([[f"{v:.5g}" if isinstance(v, float) else v for v in row] for row in found])
    passed = True
    print("series sample            divergences, again   effective draws, again   R-hat    interval           again              largest move / width")
    for series, sample, before, again, few, many, rhat, low, high, low2, high2 in found:
        move = max(abs(low - low2), abs(high - high2)) / (high - low)
        passed &= move < 0.05 and rhat < 1.01
        print(f"{series:6s} {sample[:15]:16s}  {before:5d} {again:8d}        {few:8.0f} {many:8.0f}         {rhat:.4f}   {low:+.3f} to {high:+.3f}   "
              f"{low2:+.3f} to {high2:+.3f}   {move:.3f}")
    print("check", "passed" if passed else "FAILED")
