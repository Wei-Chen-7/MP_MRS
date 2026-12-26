"""Stage 3: the full posterior of R for every spectrum, with NUTS and the same model.

Written by Claude.
Run: python fit_nuts.py      main and extra set -> results/nuts.csv   (about an hour)
Least squares describes the posterior by one point and one ellipse. NUTS draws points from the
posterior itself, so the interval may be lopsided. Two things differ from least squares:
the noise is unknown and part of the posterior, and nothing is replaced by a straight line.
The table holds 100 equally likely values of a_GABA/a_NAA for each spectrum (the 0.5, 1.5, ...,
99.5 % points of the draws). It holds no true content.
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

POINTS = np.arange(0.5, 100)  # in %, the middles of 100 equal slices
HEADER = "experiment series sample mean sd rhat effective diverging draws".split() + [f"q{k}" for k in range(100)]


def posterior(d, centre, shape, noise):
    """The model in the language of NumPyro. centre, shape, noise: from the least-squares fit."""
    # We sample z, not x itself: x = centre + shape z, with the error ellipse of least squares as the
    # shape. This is only a change of variables. In z the posterior is almost a round ball of
    # size 1, and the sampler can take big steps.
    z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real_vector, (), (m.N + 1,)))
    x = centre + shape @ z[:-1]
    r = m.residuals(x, d)
    data, limits = jnp.split(r, [4 * d["ppm"].size])  # real and imaginary part, OFF and ON
    # Every point is Normal(model, sigma), and sigma is unknown, with a flat prior for ln(sigma).
    # The baseline is integrated out: that is why its curves are taken away from the data, and why
    # it costs four numbers per curve.
    free = data.size - 4 * d["smooth"].shape[1]
    log_sigma = jnp.log(noise) + z[-1] / jnp.sqrt(2 * free)  # in units of the noise of the empty part
    numpyro.factor("data", -0.5 * jnp.sum(data**2) * jnp.exp(-2 * log_sigma) - free * log_sigma)
    numpyro.factor("soft limits", -0.5 * jnp.sum(limits**2))
    numpyro.deterministic("ratio", x[1] / x[0])


def sample(d, x, seed, draws=1000):
    """Four chains. Returns a_GABA/a_NAA with the shape (chain, draw), R-hat, effective draws, and
    the number of divergences (steps where the sampler got lost)."""
    noise = m.noise_from_misfit(x, d)
    mcmc = sampler(draws, d["t"].size, d["ppm"].size)
    mcmc.run(jax.random.PRNGKey(seed), d, x, np.linalg.cholesky(m.covariance(x, d, noise)), noise,
             extra_fields=("diverging",))
    R = np.asarray(mcmc.get_samples(group_by_chain=True)["ratio"])
    return R, float(gelman_rubin(R)), float(effective_sample_size(R)), int(mcmc.get_extra_fields()["diverging"].sum())


SAMPLERS = {}


def sampler(draws, *size):
    """Build each sampler only once per process, because compiling takes long. Data of another size
    need their own one: NumPyro stops with an error if an old sampler meets a new size."""
    if (draws, *size) not in SAMPLERS:
        SAMPLERS[draws, *size] = MCMC(NUTS(posterior), num_warmup=300, num_samples=draws, num_chains=4,
                                      chain_method="vectorized", progress_bar=False, jit_model_args=True)
    return SAMPLERS[draws, *size]


def careful_sample(d, x, seed):
    """Longer and longer chains, until the four of them agree (R-hat below 1.01).
    Returns the draws, and [mean, sd, R-hat, effective draws, divergences, draws per chain]."""
    for draws in (1000, 4000, 16000):
        ratio, rhat, effective, diverging = sample(d, x, seed, draws)
        if rhat < 1.01:
            break
    return ratio, [float(ratio.mean()), float(ratio.std()), rhat, effective, diverging, draws]


def one(job):
    """One spectrum, one line of the table."""
    seed, fit = job
    x = np.array([float(fit[f"x{i}"]) for i in range(m.N)])
    ratio, numbers = careful_sample(m.prepare(*m.load(fit["series"], fit["sample"])), x, seed)
    return [fit["experiment"], fit["series"], fit["sample"], *numbers, *map(float, np.percentile(ratio, POINTS))]


if __name__ == "__main__":
    with open("results/fits.csv") as file:
        jobs = list(enumerate(csv.DictReader(file)))
    run_and_save(one, jobs, "results/nuts.csv", HEADER)
    with open("results/nuts.csv") as file:
        rows = list(csv.DictReader(file))
    rhat = np.array([float(r["rhat"]) for r in rows])
    print(f"{len(rows)} spectra -> results/nuts.csv. R-hat: largest {rhat.max():.4f}, {np.sum(rhat >= 1.01)} at 1.01 or more. "
          f"Divergences: {sum(int(r['diverging']) for r in rows)}")
