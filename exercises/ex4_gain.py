"""Exercise 4 [ME]: show that the gain only multiplies R, so that it can wait until after the fit.

The fit gives draws of rho = a_GABA / a_NAA. We want R = c_GABA / c_NAA. The gains g_GABA and g_NAA
are not known exactly.

On paper first:
  1. Write rho with the c_m and g_m. What stands between rho and R?
  2. Look at the likelihood: which numbers does it depend on? Can one spectrum ever tell R and the
     gain apart? Say it in one sentence.
  3. So: how do you get draws of R from draws of rho and draws of the gain? Why may you draw the
     two independently of each other?
Then fill in my_draws() and run: python exercises/ex4_gain.py

Hint 1: a_m = c_m g_m.
Hint 2: write the posterior of (rho, gain) as likelihood times prior. Does the data part contain
        the gain? What does that mean for the two draws?
Hint 3 (the subtle point): step 3 uses a flat prior for rho, not for R. For a fixed gain, what is
        the difference? Compare d rho with dR.

Afterwards, to think about: check_after.py runs the full model, with R and the gain inside the
sampler, on 10 spectra. Which extra term stands there because of hint 3?
"""
import sys

import numpy as np


def my_draws(rho, gain):
    """Draws of R from draws of rho and draws of the gain (two arrays of the same length)."""
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rho = rng.normal(0.30, 0.02, 100_000)
    gain = np.exp(rng.normal(np.log(0.8), 0.15, 100_000))
    try:
        R = my_draws(rho, gain)
    except NotImplementedError:
        sys.exit("my_draws() is still empty: your turn")
    # The answer in another way: the density of R on a grid, as an integral over the gain
    grid, step = np.linspace(0.05, 1.2, 1151, retstep=True)
    g = np.exp(np.linspace(np.log(0.8) - 0.9, np.log(0.8) + 0.9, 801))
    prior = np.exp(-0.5 * (np.log(g / 0.8) / 0.15) ** 2)  # in steps of ln(gain)
    density = [np.sum(prior * g * np.exp(-0.5 * ((r * g - 0.30) / 0.02) ** 2)) for r in grid]
    below = np.cumsum(density) / np.sum(density)
    exact = [grid[np.searchsorted(below, q)] for q in (0.05, 0.5, 0.95)]
    mine = np.percentile(R, [5, 50, 95])
    print("5 %, 50 %, 95 % point of R")
    print("your draws ", *[f"{v:.3f}" for v in mine])
    print("integral   ", *[f"{v:.3f}" for v in exact])
    print("right!" if np.allclose(mine, exact, atol=0.006) else "not yet right")
