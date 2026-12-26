"""Exercise 5 [ME]: how many experiments do we need for a finite 90 % interval?

The conformal method for groups (conformal.py) collects the scores of K other experiments. Each of
these experiments has the weight 1/(K + 1). One more weight 1/(K + 1) sits at infinity, for the new
experiment whose score nobody knows. The threshold is the smallest score at which the weights,
added up from small to large scores, reach the level (0.9 for a 90 % interval).

On paper first:
  1. Draw the weights for K = 3 as a staircase. Where does the stair for infinity begin?
  2. For which K does the staircase reach 0.9 before infinity?
  3. How many experiments do we need in total, with the one that we test?
Then fill in my_smallest_K() for any level and run: python exercises/ex5_how_many.py

Hint 1: how much weight do all K experiments have together?
Hint 2: "the smallest whole number that is at least x" is math.ceil(x). A computer is not exact,
        0.3 / 0.1 gives 2.9999999999999996. So round first: math.ceil(round(x, 9)).

Afterwards, to think about: the main set alone has 8 experiments. What does that mean for the
methods F and G there? And what if one experiment is much worse than all others?
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from conformal import threshold


def my_smallest_K(level):
    """The smallest number of other experiments that gives a finite interval."""
    raise NotImplementedError


if __name__ == "__main__":
    def finite(K, level):
        """Try it out: K experiments with 4 spectra each and any scores."""
        return np.isfinite(threshold(np.arange(4.0 * K), np.repeat(np.arange(K), 4), level))

    for level in (0.5, 0.8, 0.9, 0.95, 0.99):
        try:
            K = my_smallest_K(level)
        except NotImplementedError:
            sys.exit("my_smallest_K() is still empty: your turn")
        right = finite(K, level) and (K == 1 or not finite(K - 1, level))
        print(f"level {level}: your K = {K},", "right!" if right else "not yet right")
