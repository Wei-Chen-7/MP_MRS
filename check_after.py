"""Stage 3, check: may the gain wait until after the fit?

Written by Claude. The proof is an [ME] part: exercises/ex4_gain.py.
Run: python check_after.py   (about an hour, most of it for one spectrum) -> results/check_after.csv
Way 1, after the fit: take the NUTS draws of rho = a_GABA / a_NAA and divide them by draws of the gain.
Way 2, full run: R and ln(gain) are parameters of the sampler, a_GABA = R gain a_NAA.
Both use ln(gain) ~ Normal(ln 0.8, 0.2^2), just for this test. They must give the same interval.
Both get longer chains until they have 1000 effective draws. (With shorter chains the check failed in
E10/GEL02, a spectrum with two valleys: 400 effective draws are too few to see a difference of 5 %.)
"""
import csv

from parallel import run_and_save

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size, gelman_rubin
from numpyro.infer import MCMC, NUTS

import mrs_model as m
from fit_nuts import sample

MU, SPREAD = np.log(0.8), 0.2
HEADER = "series sample rhat effective rhat_full effective_full after5 after50 after95 full5 full50 full95".split()


def full_posterior(d, centre, shape, noise):
    """As in fit_nuts.py, but with R and the gain instead of a_GABA."""
    z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real_vector, (), (m.N + 1,)))
    log_gain = numpyro.sample("log_gain", dist.Normal(MU, SPREAD))
    x = centre + shape @ z[:-1]
    R = numpyro.deterministic("R", x[1] / (centre[0] * jnp.exp(MU)))  # here x[1] is only R in other units
    x = x.at[1].set(R * jnp.exp(log_gain) * x[0])  # a_GABA = R gain a_NAA
    # Way 1 has a flat prior for a_GABA. One step dR is a step gain a_NAA dR of a_GABA.
    numpyro.factor("flat in a_GABA", log_gain + jnp.log(jnp.abs(x[0])))
    data, limits = jnp.split(m.residuals(x, d), [4 * d["ppm"].size])
    free = data.size - 4 * d["smooth"].shape[1]
    log_sigma = jnp.log(noise) + z[-1] / jnp.sqrt(2 * free)
    numpyro.factor("data", -0.5 * jnp.sum(data**2) * jnp.exp(-2 * log_sigma) - free * log_sigma)
    numpyro.factor("soft limits", -0.5 * jnp.sum(limits**2))


def full_run(d, x, seed, draws):
    """Draws of R with the shape (chain, draw)."""
    noise = m.noise_from_misfit(x, d)
    mcmc = MCMC(NUTS(full_posterior, dense_mass=True), num_warmup=1000, num_samples=draws, num_chains=4,
                chain_method="vectorized", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise)
    return np.asarray(mcmc.get_samples(group_by_chain=True)["R"])


def long_enough(chains):
    """Longer and longer chains, until they agree and have 1000 effective draws.
    Returns the draws, R-hat, and the number of effective draws."""
    for draws in (2000, 8000, 32000):
        values = chains(draws)
        rhat, effective = float(gelman_rubin(values)), float(effective_sample_size(values))
        if rhat < 1.01 and effective > 1000:
            break
    return values, rhat, effective


def one(job):
    seed, fit = job
    d = m.prepare(*m.load(fit["series"], fit["sample"]))
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    rho, *health = long_enough(lambda draws: sample(d, x, seed, draws)[0])
    after = rho.ravel() / np.exp(np.random.default_rng(seed).normal(MU, SPREAD, rho.size))
    full, *health_full = long_enough(lambda draws: full_run(d, x, seed, draws))
    return [fit["series"], fit["sample"], *health, *health_full,
            *map(float, np.percentile(after, [5, 50, 95])), *map(float, np.percentile(full, [5, 50, 95]))]


if __name__ == "__main__":
    with open("results/fits.csv") as file:
        fits = list(csv.DictReader(file))
    # Ten spectra, evenly spread over the table
    run_and_save(one, [(k, fits[k]) for k in range(7, 159, 16)], "results/check_after.csv", HEADER)
    with open("results/check_after.csv") as file:
        rows = [[*r.values()] for r in csv.DictReader(file)]
    passed = True
    print("series   effective draws   after the fit: 5, 50, 95 %      full run: 5, 50, 95 %       largest difference / width")
    for series, _, *numbers in rows:
        rhat, effective, rhat_full, effective_full, *six = map(float, numbers)
        after, full = np.array(six[:3]), np.array(six[3:])
        off = np.abs(after - full).max() / (full[2] - full[0])
        passed &= off < 0.05 and max(rhat, rhat_full) < 1.01
        print(f"{series:8s} {effective:6.0f} {effective_full:6.0f}   " + "  ".join(f"{v:7.3f}" for v in after) + "      "
              + "  ".join(f"{v:7.3f}" for v in full) + f"      {off:.3f}")
    print("check", "passed" if passed else "FAILED", "(differences below 5 % of the width)")
