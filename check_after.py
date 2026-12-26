"""Stage 3, check: may the gain wait until after the fit?

Written by Claude. The proof is an [ME] part: exercises/ex4_gain.py.
Run: python check_after.py   (about 4 minutes) -> results/check_after.csv
Way 1, after the fit: take the NUTS draws of rho = a_GABA / a_NAA and divide them by draws of the gain.
Way 2, full run: R and ln(gain) are parameters of the sampler, a_GABA = R gain a_NAA.
Both use ln(gain) ~ Normal(ln 0.8, 0.2^2), just for this test. They must give the same interval.
"""
import csv

from parallel import run

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import gelman_rubin
from numpyro.infer import MCMC, NUTS

import mrs_model as m
from fit_nuts import careful_sample

MU, SPREAD = np.log(0.8), 0.2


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


def one(job):
    seed, fit = job
    d = m.prepare(*m.load(fit["series"], fit["sample"]))
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    rho, _ = careful_sample(d, x, seed)
    gain = np.exp(np.random.default_rng(seed).normal(MU, SPREAD, rho.size))
    noise = m.noise_from_misfit(x, d)
    mcmc = MCMC(NUTS(full_posterior, dense_mass=True), num_warmup=1000, num_samples=2000, num_chains=4,
                chain_method="vectorized", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise)
    R = np.asarray(mcmc.get_samples(group_by_chain=True)["R"])
    return [fit["series"], fit["sample"], float(gelman_rubin(R)), *map(float, np.percentile(rho.ravel() / gain, [5, 50, 95])),
            *map(float, np.percentile(R, [5, 50, 95]))]


if __name__ == "__main__":
    with open("results/fits.csv") as file:
        fits = list(csv.DictReader(file))
    rows = run(one, [(k, fits[k]) for k in range(7, 159, 16)])  # ten spectra, evenly spread over the table
    with open("results/check_after.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("series sample rhat_full after5 after50 after95 full5 full50 full95".split())
        writer.writerows([[f"{v:.5g}" if isinstance(v, float) else v for v in row] for row in rows])
    passed = True
    print("series   R-hat    after the fit: 5, 50, 95 %      full run: 5, 50, 95 %       largest difference / width")
    for series, _, rhat, *six in rows:
        after, full = np.array(six[:3]), np.array(six[3:])
        off = np.abs(after - full).max() / (full[2] - full[0])
        passed &= off < 0.05 and rhat < 1.01
        print(f"{series:8s} {rhat:.4f}   " + "  ".join(f"{v:7.3f}" for v in after) + "      "
              + "  ".join(f"{v:7.3f}" for v in full) + f"      {off:.3f}")
    print("check", "passed" if passed else "FAILED", "(differences below 5 % of the width)")
