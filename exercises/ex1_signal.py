"""Exercise 1 [ME]: write the function for s(t).

    s(t) = sum_m a_m b_m(t) exp(-t / T2_m) exp(i (2 pi df t + phi)),   a_m = c_m g_m

Fill in my_signal() below, then run: python exercises/ex1_signal.py
Look at signal() in mrs_model.py only after your version works.

Hint 1: first write it for ONE metabolite. All of a, T2, df and phi are then plain numbers.
Hint 2: b has one row per metabolite and one column per time point. a[:, None] turns the list
        a into a column, so that a[:, None] * b multiplies every row by its own number.
Hint 3: exp(i ...) is np.exp(1j * ...) in Python. It is the same for all metabolites.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import mrs_model as m


def my_signal(a, T2, df, phi, b, t):
    """a, T2: one number per metabolite; df in Hz; phi in radians; b: (metabolite, time); t in s."""
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t = 0.0005 * np.arange(2048)
    b = m.simulated_signals()[1][1, :, :2048]  # the ON signals
    a, T2, df, phi = rng.uniform(0.2, 2, 6), rng.uniform(0.1, 0.2, 6), 1.7, 0.4
    try:
        mine = my_signal(a, T2, df, phi, b, t)
    except NotImplementedError:
        sys.exit("my_signal() is still empty: your turn")
    # The same signal from the function that the project uses. It works with widths, it knows
    # that the simulated lines are already 1 Hz wide, and arctanh undoes its hard limit.
    width = 1 + 1 / (np.pi * T2)
    x = np.zeros(m.N)
    x[m.GAUSS] = -20  # no Gaussian part: its width is e^-20 Hz
    x[m.AMP], x[m.WIDTH], x[m.RATIO] = a, np.log(width[0]), np.arctanh(np.log(width[1:] / width[0]))
    x[m.SHIFT], x[m.PHASE] = df, phi
    reference = np.asarray(m.signal(x, np.array([b, b]), t))[1]
    assert mine.shape == t.shape, f"s(t) should have {t.size} points, yours has the shape {mine.shape}"
    error = np.abs(mine - reference).max() / np.abs(reference).max()
    print(f"largest difference {error:.1e} of the signal:", "right!" if error < 1e-6 else "not yet right")
