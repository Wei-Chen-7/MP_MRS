"""The five exercises, solved.

Written by Claude on 2026-12-28, because the student asked for it (LOG.md). The student has not done
them yet, and the empty versions are still there. solutions.md explains every step in Chinese.
Run: python exercises/solutions.py   puts each solution into its exercise and runs the test there
"""
import math
from pathlib import Path

import numpy as np


def my_signal(a, T2, df, phi, b, t):
    each = a[:, None] * b * np.exp(-t / T2[:, None])  # one row per signal, one column per time point
    return each.sum(axis=0) * np.exp(1j * (2 * np.pi * df * t + phi))  # the rotation is the same for all


def my_fisher(a, w, f, phi, t, sigma):
    s = a * np.exp(-np.pi * w * t + 1j * (2 * np.pi * f * t + phi))
    slopes = np.array([s / a, -np.pi * t * s, 2j * np.pi * t * s, 1j * s])  # ds/da, ds/dw, ds/df, ds/dphi
    return (slopes.conj() @ slopes.T).real / sigma**2  # the matrix product is the sum over all time points


def my_coverage(low, high, truth):
    return np.mean((low <= truth) & (truth <= high))


def my_draws(rho, gain):
    return rho / gain


def my_smallest_K(level):
    return math.ceil(round(level / (1 - level), 9))  # from K / (K + 1) >= level


if __name__ == "__main__":
    solutions = {"ex1_signal": my_signal, "ex2_fisher": my_fisher, "ex3_coverage": my_coverage,
                 "ex4_gain": my_draws, "ex5_how_many": my_smallest_K}
    for name, solution in solutions.items():
        print(f"--- {name}")
        path, start = Path(__file__).parent / f"{name}.py", 'if __name__ == "__main__":'
        before, test = path.read_text().split(start)
        code = f"{before}{solution.__name__} = solution\n{start}{test}"
        exec(compile(code, path, "exec"), {"__name__": "__main__", "__file__": str(path), "solution": solution})
