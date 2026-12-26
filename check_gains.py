"""Stage 2, check (b): do we get the gains that the authors of the data found?

Run: python check_gains.py
Their recipe (Ma et al., https://arxiv.org/abs/2602.20289v2, Appendix D.2): size (magnitude) of
the OFF spectrum, true mixture fixed, one gain per metabolite for the whole series, gain of NAA = 1.
Free for each spectrum: amplitude, constant baseline, line width, shift. The signals are filled up
with zeros so that 1.0 to 4.5 ppm has 2048 points (Section 3.4).
One detail is only in their code (https://qyber.black/mrs/code-mrsnet, etc/metabolite_gain_fit.py):
they do not add up the squares of the differences. Their "soft L1" sum counts a difference much
bigger than the noise only once, not squared. So the tops of the big peaks, which no simulated line
matches perfectly, do not decide everything. We print both ways; theirs decides the check.
Table 30 of the same paper has their results. The check passes if we are within 0.10.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

import mrs_model as m
from samples import content

EXPORT = "MEGA_RAW_Combi_WS_ON"  # the one that the paper used for these two series
NAMES = {"NAA": "n-acetylaspartate", "GABA": "gaba", "Glu": "glutamate", "Gln": "glutamine", "Cr": "creatine"}
PAPER = {"E3": {"Cr": 1.12, "GABA": 0.84, "Glu": 1.09}, "E14": {"Cr": 0.94, "GABA": 0.70, "Glu": 0.85}}


def read_series(series):
    """Size of the OFF spectra between 1.0 and 4.2 ppm, and the simulated signals times content."""
    sizes, mixtures = [], []
    for sample, c in content(series).items():
        y, t, f0 = m.load(series, sample, EXPORT)
        length = round(2048 / (3.5 * f0 * t[1]))  # points after filling up with zeros
        spectrum = np.abs(np.fft.fft(y[0], length))
        ppm = m.CENTRE + np.fft.fftfreq(length, t[1]) / f0
        window = np.flatnonzero((ppm > 1.0) & (ppm < 4.2))
        sizes.append(spectrum[window] / spectrum[window].max())
        mixtures.append([c.get(NAMES[name], 0) for name in NAMES])
    t_basis, signals = m.simulated_signals()
    off = np.array([*signals[0][:4], signals[0][4] + signals[0][5]])  # both creatine lines together
    basis = m.CubicSpline(t_basis, off, axis=1)(t)
    # Bring the largest value of each simulated mixture near 1, so that all amplitudes are near 1
    scale = np.abs(np.fft.fft(np.array(mixtures) @ basis, axis=1)).max(axis=1)
    return np.array(sizes), np.array(mixtures) / scale[:, None], basis, t, window, length


def gains(series, loss, noise=0.01):
    """The four gains. noise: where soft L1 starts to be soft, in units of the tallest point."""
    sizes, mixtures, basis, t, window, length = read_series(series)
    n = len(sizes)

    @jax.jit
    def difference(p):
        """p holds 4 gains (GABA, Glu, Gln, Cr), then for each spectrum: amplitude, baseline, width, shift"""
        gain = jnp.concatenate([jnp.ones(1), p[:4]])
        amplitude, baseline, width, shift = p[4:].reshape(4, n)
        line = jnp.exp((-jnp.pi * width + 2j * jnp.pi * shift)[:, None] * t)
        spectrum = jnp.fft.fft((mixtures * gain) @ basis * line, length, axis=1)[:, window]
        return (sizes - amplitude[:, None] * jnp.abs(spectrum) - baseline[:, None]).ravel()

    slope = jax.jit(jax.jacfwd(difference))
    start = np.concatenate([np.ones(4), np.full(n, 2.0), np.zeros(n), np.full(n, 1.5), np.zeros(n)])
    fit = least_squares(lambda p: np.asarray(difference(p)), start, jac=lambda p: np.asarray(slope(p)), x_scale="jac",
                        loss=loss, f_scale=noise)
    return dict(zip(["GABA", "Glu", "Gln", "Cr"], fit.x[:4]))


if __name__ == "__main__":
    m.FILTER = {}  # the paper used the files as they are
    passed = True
    print("series metabolite   paper    soft L1 (as the paper)    least squares")
    for series, paper in PAPER.items():
        soft, squares = gains(series, "soft_l1"), gains(series, "linear")
        for name, theirs in paper.items():
            passed &= abs(soft[name] - theirs) <= 0.10
            print(f"{series:7s}{name:13s}{theirs:.2f}     {soft[name]:.2f} ({soft[name] - theirs:+.2f})"
                  f"              {squares[name]:.2f} ({squares[name] - theirs:+.2f})")
    print("check (b)", "passed" if passed else "FAILED")
