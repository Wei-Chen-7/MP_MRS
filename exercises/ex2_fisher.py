"""Exercise 2 [ME]: derive the Fisher matrix and get the error bar of an amplitude.

Take one single line, measured at the times t with white noise. The real and the imaginary part
of every point have their own noise, both with standard deviation sigma:

    s(t) = a exp(-pi w t) exp(i (2 pi f t + phi)),   unknown: a, w, f, phi

On paper first:
  1. Write down the log-likelihood of all points.
  2. Show that F_jk = -E[second derivative by p_j and p_k] needs only the FIRST derivatives of s.
  3. Work out the four derivatives of s.
Then fill in my_fisher() and run: python exercises/ex2_fisher.py

Hint 1: the noise is Gaussian, so the log-likelihood is a constant minus a sum of squares.
Hint 2: in the second derivative of the squares, one term contains (data - model). What is its mean?
Hint 3: the size of a complex number z squared is real(z)**2 + imag(z)**2. Treat the real and the
        imaginary part like two separate measurements.

Afterwards, to think about: mrs_model.covariance() does the same for 22 parameters, but lets the
computer take the derivatives. Which line there is your sum over all points?
"""
import sys

import numpy as np


def my_fisher(a, w, f, phi, t, sigma):
    """The 4 x 4 Fisher matrix for the parameters in the order a, w, f, phi."""
    raise NotImplementedError


if __name__ == "__main__":
    t, sigma = 0.0008 * np.arange(2048), 0.3
    p = np.array([1.0, 2.0, 5.0, 0.3])
    try:
        F = my_fisher(*p, t, sigma)
    except NotImplementedError:
        sys.exit("my_fisher() is still empty: your turn")

    # Test without any formula: simulate 4000 noisy signals, fit each one, look at the spread
    def line(q):
        return q[0] * np.exp(-np.pi * q[1] * t + 1j * (2 * np.pi * q[2] * t + q[3]))

    rng = np.random.default_rng(0)
    step = 1e-5 * np.eye(4)
    slope = np.array([(line(p + h) - line(p - h)) / 2e-5 for h in step])  # slopes, measured
    slope = np.concatenate([slope.real, slope.imag], axis=1)
    fits = []
    for _ in range(4000):
        noise = rng.normal(0, sigma, 2 * t.size)
        fits.append(np.linalg.lstsq(slope.T, noise, rcond=None)[0])  # how far the fit moves
    spread = np.std(fits, axis=0)
    mine = np.sqrt(np.diag(np.linalg.inv(F)))
    print("error bar of      a        w        f        phi")
    print("your Fisher  ", *[f"{v:.5f} " for v in mine])
    print("4000 fits    ", *[f"{v:.5f} " for v in spread])
    print("right!" if np.allclose(mine, spread, rtol=0.05) else "not yet right")
