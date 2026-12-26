"""Coverage, width and interval score, with errors from whole experiments (PREREG.md, section 7).

Written by Claude. The coverage function is an [ME] part: the student writes it in
exercises/ex3_coverage.py and has not done this yet.
"""
import numpy as np
from scipy.stats import norm, t

LEVELS = (0.5, 0.8, 0.9)


def score(low, high, truth, level):
    """Interval score: the width, plus a fine if the truth lies outside. Lower is better."""
    outside = np.maximum(low - truth, 0) + np.maximum(truth - high, 0)
    return high - low + 2 / (1 - level) * outside


def bootstrap(numbers, n, draws=10_000, seed=2026):
    """Draw whole experiments again and again, with replacement. Returns (value, lower end, upper end
    of the 95 % range) for each number.

    numbers(times): the numbers when experiment k counts times[:, k] times (one row for each draw).
    With n = 11 experiments the usual 2.5th and 97.5th percentile lie too close together. We go
    further out, to Phi(-sqrt(n / (n - 1)) t), t = 2.23 for n = 11 (Hesterberg,
    https://arxiv.org/abs/1411.5279, Section 5.3)."""
    chosen = np.random.default_rng(seed).integers(n, size=(draws, n))
    again = numbers(np.array([np.bincount(row, minlength=n) for row in chosen], dtype=float))
    tail = 100 * norm.cdf(-np.sqrt(n / (n - 1)) * t.ppf(0.975, n - 1))  # 0.97 % for n = 11
    value = numbers(np.ones((1, n)))[:, 0]
    return np.column_stack([value, *np.percentile(again, [tail, 100 - tail], axis=1)])


def difference(new, old, experiment, **options):
    """Mean difference of two scores of the same spectra, with its 95 % range. Below 0: new is better."""
    names, number = np.unique(experiment, return_inverse=True)

    def numbers(times):
        weight = times[:, number]
        return (weight @ (new - old) / weight.sum(axis=1))[None]

    return bootstrap(numbers, len(names), **options)[0]


def summary(low, high, truth, experiment, level, **options):
    """The four numbers of PREREG.md, each as (value, lower end, upper end of its 95 % range)."""
    low, high, truth = map(np.asarray, (low, high, truth))
    hit = ((low <= truth) & (truth <= high)).astype(float)
    fine = score(low, high, truth, level)
    names, number = np.unique(experiment, return_inverse=True)  # number: 0, 0, ..., 1, 1, ..., n - 1
    n = len(names)
    hit_share = np.bincount(number, hit) / np.bincount(number)  # coverage inside each experiment
    order = np.argsort(high - low)

    def numbers(times):
        """The four numbers. Each row of times says how often each experiment counts."""
        weight = times[:, number]  # a spectrum counts as often as its experiment
        total = weight.sum(axis=1)
        # The median: go through the widths from small to large until half of the weight is reached
        reached = np.cumsum(weight[:, order], axis=1) >= total[:, None] / 2
        median = (high - low)[order][np.argmax(reached, axis=1)]
        return np.array([weight @ hit / total, times @ hit_share / n, median, weight @ fine / total])

    return dict(zip(("coverage", "coverage_equal", "width", "score"), bootstrap(numbers, n, **options)))


if __name__ == "__main__":
    # Test on made-up numbers with known answers. 11 groups, estimates with sd 1.
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(11), 1000)
    truth = np.zeros(11_000)
    estimate = rng.normal(size=11_000)
    for name, z, expected in (("right size", 1.645, 0.90), ("half the size", 1.645 / 2, 0.589)):
        s = summary(estimate - z, estimate + z, truth, group, 0.9, draws=1000)
        print(f"{name:14s} coverage {s['coverage'][0]:.3f} (on paper {expected}), width {s['width'][0]:.2f}, "
              f"score {s['score'][0]:.2f}")
        assert abs(s["coverage"][0] - expected) < 0.01
    # The score must be best for the right size: try many sizes
    sizes = np.linspace(0.8, 3, 23)
    best = sizes[np.argmin([score(estimate - z, estimate + z, truth, 0.9).mean() for z in sizes])]
    print(f"best score at {best:.2f} sd (on paper 1.645)")
    assert abs(best - 1.645) < 0.15
    # Is the 95 % range of the bootstrap right? 11 groups of 13, each group has its own shift
    inside = 0
    for trial in range(1000):
        shift = np.repeat(rng.normal(size=11), 13)
        e = shift + rng.normal(size=143)
        z = 1.645
        s = summary(e - z, e + z, np.zeros(143), np.repeat(np.arange(11), 13), 0.9, draws=300, seed=trial)
        inside += s["coverage"][1] <= 0.7552 <= s["coverage"][2]  # P(|N(0,2)| < 1.645) = 0.7552
    print(f"95 % range of the bootstrap contains the true coverage in {100 * inside / 1000:.0f} % of 1000 trials")
