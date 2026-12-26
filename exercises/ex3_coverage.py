"""Exercise 3 [ME]: write the coverage function.

You get three lists: the lower ends, the upper ends, and the true values. Return the share of
intervals that contain the truth, a number between 0 and 1.
Fill in my_coverage(), then run: python exercises/ex3_coverage.py
Look at coverage.py only after your version works.

Hint 1: low <= truth gives a list of True and False. How do you join two such lists with "and"?
Hint 2: the mean of a list of True and False is the share of True.

Afterwards, to think about: the test below uses 13 spectra from each of 11 experiments, and all
spectra of one experiment share the same error. Run it a few times with another seed. How much
does the coverage jump? Would 143 independent spectra jump as much?
"""
import sys

import numpy as np


def my_coverage(low, high, truth):
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    try:
        small = my_coverage(np.array([0, 0, 3, 1]), np.array([2, 1, 4, 2]), np.array([1, 2, 1, 2]))
    except NotImplementedError:
        sys.exit("my_coverage() is still empty: your turn")
    print("four intervals by hand:", small, "right!" if small == 0.5 else "not yet right, draw them on paper")
    error = rng.normal(size=100_000)
    print(f"error bars of the right size, 90 % intervals: {my_coverage(error - 1.645, error + 1.645, 0 * error):.3f}")
    shared = np.repeat(rng.normal(size=11), 13) * 0.8 + rng.normal(size=143) * 0.6
    print(f"11 experiments with a shared error, same bars: {my_coverage(shared - 1.645, shared + 1.645, 0 * shared):.3f}")
