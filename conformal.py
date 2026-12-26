"""Stage 4: stretch the error bars until they fit, with the conformal method for groups.

Written by Claude (PREREG.md, section 6, methods F and G). The method: Lee, Barber & Willett,
https://arxiv.org/abs/2306.06342v4, equation (6).

The idea on a small example. The error bar of one spectrum was 0.02, and the truth was 0.05 away: the
score is 2.5, "this bar was 2.5 times too short". We collect the scores of all other experiments and
stretch the new bar by a score that only a few of them exceed.

Spectra of one experiment are not independent. So every experiment has the same weight 1/(K + 1),
no matter how many spectra it has, and shares it out among its spectra. One more weight 1/(K + 1)
stands for the new experiment. Its score is unknown, so it counts as infinitely large.
"""
import numpy as np


def threshold(scores, group, level):
    """The factor by which the new error bar is stretched. It can be infinite."""
    scores, group = np.asarray(scores), np.asarray(group)
    names, number = np.unique(group, return_inverse=True)
    weight = 1 / ((len(names) + 1) * np.bincount(number)[number])
    order = np.argsort(scores)
    reached = np.cumsum(weight[order]) >= level - 1e-12  # the small number is for rounding errors
    return scores[order][np.argmax(reached)] if reached.any() else np.inf


if __name__ == "__main__":
    # Check on simulated groups. The error bars are 1, but in truth the errors are bigger, and the
    # spectra of one group share a part of their error. Group sizes as in our data.
    rng = np.random.default_rng(0)
    sizes = np.array([13, 13, 52, 8, 8, 16, 3, 9, 16, 5, 20])
    hits, plain, trials = {level: [] for level in (0.5, 0.8, 0.9)}, [], 4000
    for trial in range(trials):
        group = np.repeat(np.arange(11), rng.permutation(sizes))
        size = np.exp(rng.normal(0.3, 0.5, 11))  # each group has its own size of errors
        error = np.abs(size[group] * (0.8 * rng.normal(size=11)[group] + 0.6 * rng.normal(size=group.size)))
        new = group == 0
        for level in hits:
            hits[level].append(np.mean(error[new] <= threshold(error[~new], group[~new], level)))
        plain.append(np.mean(error[new] <= 1.645))
    print(f"{trials} simulated data sets with 11 groups. Mean coverage in the group that was left out:")
    print(f"  90 % interval, not stretched: {100 * np.mean(plain):.1f} %")
    for level, found in hits.items():
        top = 100 * (level + 2 / 11)
        print(f"  {100 * level:.0f} % interval, stretched: {100 * np.mean(found):.1f} % "
              f"(+-{100 * np.std(found) / trials**0.5:.1f}), the theorem says {100 * level:.0f} to {min(top, 100):.0f} %")
        assert np.mean(found) > level - 3 * np.std(found) / trials**0.5
    print("check passed")
