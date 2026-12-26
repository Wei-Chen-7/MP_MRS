"""Stage 1, check 2: does the fit of a simulated spectrum give back what we put in?

Written by Claude. Run: python check_model.py   (about 2 minutes)
Part 1 has almost no noise: every amplitude must come back within 0.1 %.
Part 2 has the noise of a real E3 spectrum: the errors must be about as big as the error bars.
"""
from parallel import run

import numpy as np

import mrs_model as m

SAMPLE = "E3", "GABA05_NAA_15mM_Cr_8mM_Glu_12mM_Gln_3mM"  # we copy its time axis and its noise

# What we put in: 15 mM NAA, 5 mM GABA, 12 mM Glu, 3 mM Gln, 8 mM Cr, lines 2.2 Hz wide,
# and small differences in width and position between the signals
TRUTH = np.zeros(m.N)
TRUTH[m.AMP] = np.array([15, 5, 12, 3, 8, 8]) / 11
TRUTH[m.WIDTH] = np.log(2.2)
TRUTH[m.RATIO] = [-0.3, 0.2, 0.1, -0.2, 0.0]
TRUTH[m.OWN] = [-1.0, -0.5, 0.5, -0.5, 1.0]
TRUTH[m.SHIFT] = [-0.2, -0.1]
TRUTH[m.PHASE] = [0.1, 0.05]
TRUTH[m.GAUSS] = np.log(0.8)


def simulate(x, d, rng, baseline=0.02):
    """A copy of the sample d with a simulated spectrum: model + smooth baseline + noise."""
    points, curves = d["smooth"].shape
    weights = rng.normal(size=(2, curves, 2)) @ np.array([1, 1j])  # random size of each curve
    smooth = weights @ d["smooth"].T * np.sqrt(points) * baseline / np.sqrt(curves)
    noise = rng.normal(size=(2, points, 2)) @ np.array([1, 1j]) * d["noise"]
    return {**d, "Y": np.asarray(m.model(x, d)) + smooth + noise}


def one(job):
    """Simulate and fit once. Returns the errors of the amplitudes and their error bars."""
    seed, noise = job
    d = m.prepare(*m.load(*SAMPLE))
    s = simulate(TRUTH, {**d, "noise": noise or d["noise"]}, np.random.default_rng([1, seed]))
    x = m.fit(s)
    return (x - TRUTH)[m.AMP], np.sqrt(np.diag(m.covariance(x, s)))[m.AMP]


if __name__ == "__main__":
    results = run(one, [(0, 1e-5)] + [(seed, None) for seed in range(1, 101)])
    off = np.abs(results[0][0] / TRUTH[m.AMP]).max()
    print(f"almost no noise: largest error of an amplitude {100 * off:.4f} %")
    pulls = np.array([error / sd for error, sd in results[1:]])
    print("noise of E3, 100 spectra: error / error bar for each amplitude")
    for name, mean, spread in zip(m.SIGNALS, pulls.mean(0), pulls.std(0)):
        print(f"  {name:7s} mean {mean:+.2f}   spread {spread:.2f}")
    # A spread of 1 means: the error bars have the right size. 100 spectra give it to +-0.07.
    print("check", "passed" if off < 1e-3 and np.all(np.abs(pulls.std(0) - 1) < 0.25) else "FAILED")
