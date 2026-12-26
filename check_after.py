"""Stage 3, check: may the gain wait until after the fit?

Written by Claude. The proof is an [ME] part: exercises/ex4_gain.py.
Run: python check_after.py   (about an hour) -> results/check_after.csv
Way 1, after the fit: take the NUTS draws of rho = a_GABA / a_NAA and divide them by draws of the gain.
Way 2, full run: R and ln(gain) are parameters of the sampler, a_GABA = R gain a_NAA.
Both use ln(gain) ~ Normal(ln 0.8, 0.2^2), just for this test. They must give the same interval.

One of the ten spectra, E10/GEL02, has two valleys. The small one holds about 4 % of the draws, so
the 5 % point sits at the edge between them, and it jumps from run to run, whatever the way. There the check fails
(see LOG.md). So there is a second comparison without this noise: the draws of rho from way 2 itself, divided by
new draws of the gain.
"""
import csv

from parallel import run_and_save

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

import mrs_model as m
from fit_nuts import careful_sample, draw_until_enough

MU, SPREAD = np.log(0.8), 0.2
ENOUGH = 2000  # effective draws, more than usual, because we compare two runs
POINTS = (5, 50, 95)
HEADER = "series sample effective rhat_full effective_full".split()
HEADER += [f"{way}{k}" for way in ("after", "full", "same_rho") for k in POINTS]


def full_posterior(d, centre, shape, noise):
    """As in fit_nuts.py, but with R and the gain instead of a_GABA."""
    z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real_vector, (), (m.N + 1,)))
    log_gain = numpyro.sample("log_gain", dist.Normal(MU, SPREAD))
    x = centre + shape @ z[:-1]
    R = x[1] / (centre[0] * jnp.exp(MU))  # here x[1] is only R in other units
    x = x.at[1].set(R * jnp.exp(log_gain) * x[0])  # a_GABA = R gain a_NAA
    numpyro.deterministic("R and rho", jnp.stack([R, x[1] / x[0]]))
    # Way 1 has a flat prior for a_GABA. One step dR is a step gain a_NAA dR of a_GABA.
    numpyro.factor("flat in a_GABA", log_gain + jnp.log(jnp.abs(x[0])))
    data, limits = jnp.split(m.residuals(x, d), [4 * d["ppm"].size])
    free = data.size - 4 * d["smooth"].shape[1]
    log_sigma = jnp.log(noise) + z[-1] / jnp.sqrt(2 * free)
    numpyro.factor("data", -0.5 * jnp.sum(data**2) * jnp.exp(-2 * log_sigma) - free * log_sigma)
    numpyro.factor("soft limits", -0.5 * jnp.sum(limits**2))


def one(job):
    seed, fit = job
    d = m.prepare(*m.load(fit["series"], fit["sample"]))
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    rng = np.random.default_rng(seed)
    gains = lambda n: np.exp(rng.normal(MU, SPREAD, n))

    rho, numbers = careful_sample(d, x, seed, ENOUGH)  # way 1
    after = rho.ravel() / gains(rho.size)

    noise = m.noise_from_misfit(x, d)  # way 2
    mcmc = MCMC(NUTS(full_posterior, dense_mass=True), num_warmup=1000, num_samples=1000, num_chains=4,
                chain_method="vectorized", progress_bar=False, jit_model_args=True)
    both, (rhat, effective, *_) = draw_until_enough(
        mcmc, "R and rho", seed, d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise, enough=ENOUGH)
    full, own_rho = both[..., 0], both[..., 1]
    same_rho = own_rho.ravel() / gains(own_rho.size)
    return [fit["series"], fit["sample"], numbers[3], rhat, effective,
            *(float(v) for R in (after, full, same_rho) for v in np.percentile(R, POINTS))]


if __name__ == "__main__":
    with open("results/fits.csv") as file:
        fits = list(csv.DictReader(file))
    # Ten spectra, evenly spread over the table
    run_and_save(one, [(k, fits[k]) for k in range(7, 159, 16)], "results/check_after.csv", HEADER)
    with open("results/check_after.csv") as file:
        rows = [[*r.values()] for r in csv.DictReader(file)]
    failed, second = [], 0
    print("series   effective draws   after the fit: 5, 50, 95 %      full run: 5, 50, 95 %       largest difference / width"
          "\n                                                                                       normal, same draws of rho")
    for series, sample, *numbers in rows:
        effective, rhat, effective_full, *nine = map(float, numbers)
        after, full, same_rho = np.reshape(nine, (3, 3))
        off, off_same = (np.abs(R - full).max() / (full[2] - full[0]) for R in (after, same_rho))
        if off >= 0.05 or rhat >= 1.01:
            failed.append(f"{series}/{sample}")
        second = max(second, off_same)
        print(f"{series:8s} {effective:6.0f} {effective_full:6.0f}   " + "  ".join(f"{v:7.3f}" for v in after) + "      "
              + "  ".join(f"{v:7.3f}" for v in full) + f"      {off:.3f}   {off_same:.3f}")
    print("differences below 5 % of the width:", f"FAILED for {', '.join(failed)}" if failed else "passed")
    print(f"with the same draws of rho on both sides the largest difference is {100 * second:.1f} % of the width")
