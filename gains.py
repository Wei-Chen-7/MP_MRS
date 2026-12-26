"""Stage 3: what do the other experiments teach about the gain g = g_GABA / g_NAA?

Written by Claude (PREREG.md, section 6, methods D and E).

One spectrum only gives rho = a_GABA / a_NAA = g R, never g and R alone. In the other experiments
we know R, so there we can see g. The model for spectrum j of experiment e:

    rho_j ~ Normal(G_e R_j,  s_j^2 + offset^2 + (scatter G_e R_j)^2),    ln G_e ~ Normal(mu, between^2)

s_j is the error bar of the fit. between says how much the gain changes from one experiment to the
next, scatter how much it changes inside one experiment. The offset is there even without GABA.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import gelman_rubin
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)


def gain_model(rho, s, R, group, experiments, use, with_offset, prior):
    """use: True for the spectra that we may learn from, False for those that we may not look at.
    prior: 1 for the priors of PREREG.md, 2 for priors that are twice as wide."""
    mu = numpyro.sample("mu", dist.Normal(0, 0.5 * prior))
    between = numpyro.sample("between", dist.HalfNormal(0.5 * prior))
    scatter = numpyro.sample("scatter", dist.HalfNormal(0.5 * prior))
    offset = numpyro.sample("offset", dist.HalfNormal(0.05 * prior)) * with_offset
    z = numpyro.sample("z", dist.Normal(0, 1).expand([experiments.size]))
    G = numpyro.deterministic("G", jnp.exp(mu + between * z))[group]
    spread = jnp.sqrt(s**2 + offset**2 + (scatter * G * R) ** 2)
    with numpyro.handlers.mask(mask=use):
        numpyro.sample("rho", dist.Normal(G * R, spread), obs=rho)


@jax.jit  # compiled once per process, which takes longer than one run
def sample(key, *data):
    """Four chains with 1000 draws each, after 1000 steps of warm-up."""
    mcmc = MCMC(NUTS(gain_model, target_accept_prob=0.95), num_warmup=1000, num_samples=1000, num_chains=4,
                chain_method="vectorized", progress_bar=False)
    mcmc.run(key, *data, extra_fields=("diverging",))
    return mcmc.get_samples(group_by_chain=True), mcmc.get_extra_fields()["diverging"].sum()


def learn(rho, s, R, group, leave_out, with_offset, prior=1.0, seed=0):
    """Draws of (gain, offset) for a new spectrum of an experiment in leave_out, and two signs of
    health: the largest R-hat, and the number of divergences (steps where the sampler got lost).

    group: the number of the experiment of each spectrum. The experiments in leave_out teach nothing:
    their true R is replaced by 0 and their spectra are masked. Such an experiment still has its own G
    in the model. No data pull on it, so its draws say what we expect of a new experiment. All of them
    are equally new, so one result serves every experiment in leave_out."""
    use = ~np.isin(group, leave_out)
    draws, diverging = sample(jax.random.PRNGKey(seed), jnp.array(rho), jnp.array(s),
                              jnp.array(np.where(use, R, 0.0)), jnp.array(group), jnp.arange(group.max() + 1),
                              jnp.array(use), float(with_offset), prior)
    rhat = max(float(gelman_rubin(draws[k])) for k in ("mu", "between", "scatter", "offset"))
    draws = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in draws.items()}
    rng = np.random.default_rng(seed)
    n = len(draws["mu"])
    gain = draws["G"][:, leave_out[0]] * np.exp(draws["scatter"] * rng.normal(size=n))
    return gain, draws["offset"] * with_offset * rng.normal(size=n), rhat, int(diverging)


def repaired(quantiles, gain, offset):
    """Draws of R = (rho - offset) / gain for one spectrum.

    quantiles: 100 equally likely values of rho from NUTS. Each one meets every draw of the gain."""
    return ((quantiles[:, None] - offset) / gain).ravel()
