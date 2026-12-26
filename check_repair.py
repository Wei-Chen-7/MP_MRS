"""Stage 4, check on simulated experiments: do the repairs D to G give the right coverage?

Written by Claude. Run: python check_repair.py   (about 10 minutes) -> results/check_repair.csv
Part 1, no peeking: we replace the true R of the tested experiment by nonsense. Its repaired intervals
must not change at all.
Part 2: each data set copies our design, the same 11 experiments with the same true R and the same error
bars. The gains, the scatter and the offsets are drawn by chance. Then one experiment is left out, the
others teach, and we count how often the repaired intervals contain the true R of the one left out.
World 1 is the world that the methods D, E and G believe in. In world 2 the gains do not follow a
normal distribution: one experiment in six has a gain that is only half as big.
"""
import csv
import sys

from parallel import run, run_and_save

import numpy as np
from scipy.stats import norm

from conformal import threshold
from coverage import LEVELS
from intervals import read_nuts
from repair import repair

GAIN, BETWEEN, SCATTER, OFFSET = 0.8, 0.2, 0.08, 0.02


def simulated_table(world, seed):
    """Our design with simulated gains, scatter, offsets and noise. Also returns the random generator."""
    rng = np.random.default_rng([world, seed])
    table = read_nuts()
    names, group = np.unique(table["experiment"], return_inverse=True)
    n, sd = len(group), table["sd"]
    gain = GAIN * np.exp(BETWEEN * rng.normal(size=len(names)))
    if world == 2:
        gain[rng.random(len(names)) < 1 / 6] *= 0.5
    mean = (gain[group] * table["truth"] * (1 + SCATTER * rng.normal(size=n))
            + OFFSET * rng.normal(size=n) + sd * rng.normal(size=n))
    draws = mean[:, None] + sd[:, None] * norm.ppf((np.arange(100) + 0.5) / 100)
    return table | {"mean": mean, "draws": draws}, rng


def half(ends):
    """Half the width of the 90 % interval, from the columns of ENDS in repair.py."""
    return (ends[:, 5] - ends[:, 4]) / 2


def repaired_intervals(table, tested):
    """The intervals of D, E, F and G for the tested experiment: arrays (spectrum, level, end)."""
    experiment, truth, mean, sd = table["experiment"], table["truth"], table["mean"], table["sd"]
    new = np.flatnonzero(experiment == tested)
    ends = {}
    for method in "DE":
        _, median, e, _ = repair(table, [tested], method == "E")
        ends[method] = e.reshape(len(new), len(LEVELS), 2)
    size_e = half(e)
    # F: scores of the plain error bars. G: scores of E, learned without this pair of experiments
    plain, inner = np.abs(truth - mean) / sd, np.zeros(len(truth))
    for other in np.unique(experiment[experiment != tested]):
        rows, m, e, _ = repair(table, [tested, other], True)
        inner[rows] = np.abs(truth[rows] - m) / half(e)
    others = (experiment != tested) & (truth > 0)
    for method, scores, centre, size in (("F", plain, mean[new], sd[new]), ("G", inner, median, size_e)):
        stretch = np.array([threshold(scores[others], experiment[others], level) for level in LEVELS])
        ends[method] = centre[:, None, None] + size[:, None, None] * stretch[:, None] * np.array([-1, 1])
    return new, ends


def peek(tested):
    """The largest change of an interval when the true R of the tested experiment is nonsense."""
    table, rng = simulated_table(1, 0)
    _, honest = repaired_intervals(table, tested)
    nonsense = np.where(table["experiment"] == tested, rng.uniform(0, 5, len(table["truth"])), table["truth"])
    _, again = repaired_intervals(table | {"truth": nonsense}, tested)
    return max(float(np.abs(honest[method] - again[method]).max()) for method in "DEFG")


def one(job):
    """One simulated data set. Returns the coverage of each method and level in the experiment left out."""
    table, rng = simulated_table(*job)
    tested = rng.choice(np.unique(table["experiment"]))
    new, ends = repaired_intervals(table, tested)
    gaba = table["truth"][new] > 0
    truth = table["truth"][new][gaba, None]
    out = [*job, tested]
    for method in "DEFG":
        low, high = ends[method][gaba, :, 0], ends[method][gaba, :, 1]
        out += [*map(float, ((low <= truth) & (truth <= high)).mean(axis=0)), float(np.median((high - low)[:, -1]))]
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    change = max(run(peek, ["E4", "E10", "E14", "E16"]))
    print(f"no peeking: with a nonsense truth the intervals change by {change:g}:", "passed" if change == 0 else "FAILED")

    header = "world seed tested".split() + [f"{m}_{c}" for m in "DEFG" for c in ("50", "80", "90", "width90")]
    run_and_save(one, [(world, seed) for world in (1, 2) for seed in range(n)], "results/check_repair.csv", header)
    with open("results/check_repair.csv") as file:
        rows = list(csv.DictReader(file))
    print("Mean coverage in the experiment left out (+- its sampling error), and the median width at 90 %")
    for world in "12":
        mine = [r for r in rows if r["world"] == world]
        for method in "DEFG":
            values = 100 * np.array([[float(r[f"{method}_{c}"]) for c in ("50", "80", "90")] for r in mine])
            error = values.std(0) / np.sqrt(len(values))
            width = np.median([float(r[f"{method}_width90"]) for r in mine])
            print(f"world {world}, {method}:  " + "   ".join(f"{100 * level:.0f} %: {a:4.1f} +- {b:.1f}"
                  for level, a, b in zip(LEVELS, values.mean(0), error)) + f"   width {width:.3f}")
