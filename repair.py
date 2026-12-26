"""Stage 3 and 4: the repaired estimates, methods D, E and the inner part of G (PREREG.md, section 6).

Written by Claude. Run: python repair.py   (about 5 minutes) -> results/repaired.csv
Leave one experiment out, learn the gain from all others, and repair the one that was left out.
For method G we also leave out two at a time: see method_g in intervals.py.
"""
import csv
from itertools import combinations

from parallel import run

import numpy as np

from coverage import LEVELS
from gains import learn, repaired
from intervals import read_nuts
from samples import EXTRA, MAIN

LEFT_OUT = {"all 11 experiments": [], "main set": [*EXTRA], "without E10": ["E10"],  # the three analyses of the plan
            "without E5": ["E5"]}  # added after the result was seen
WITH_F_AND_G = ["all 11 experiments", "without E10"]
PRIORS = {"priors half as wide": 0.5, "priors twice as wide": 2.0}  # one thing changed, method D only
ENDS = [50 * (1 + side * level) for level in LEVELS for side in (-1, 1)]  # 25, 75, 10, 90, 5, 95 %


def repair(table, leave_out, with_offset, prior=1.0):
    """Learn from all experiments except those in leave_out, then repair the spectra of leave_out.

    Returns their row numbers in the table, the median of R for each of them, the ends of the intervals
    (columns as in ENDS), and what was learned: (median gain, spread of ln gain, spread of the offset,
    R-hat, divergences)."""
    names, group = np.unique(table["experiment"], return_inverse=True)
    left = np.flatnonzero(np.isin(names, leave_out))
    gain, offset, rhat, diverging = learn(table["mean"], table["sd"], table["truth"], group, left, with_offset, prior)
    rows = np.flatnonzero(np.isin(group, left))
    median, ends = np.empty(len(rows)), np.empty((len(rows), len(ENDS)))
    for k, i in enumerate(rows):
        R = repaired(table["draws"][i], gain, offset)
        median[k], ends[k] = np.median(R), np.percentile(R, ENDS)
    return rows, median, ends, (float(np.median(gain)), float(np.log(gain).std()), float(offset.std()), rhat, diverging)


def one(job):
    """One time learning on the real spectra. Returns lines for the table."""
    analysis, method, leave_out = job
    table = read_nuts(left_out=LEFT_OUT.get(analysis, []))
    rows, median, ends, learned = repair(table, leave_out, method == "E", PRIORS.get(analysis, 1.0))
    return [[analysis, method, "+".join(leave_out), table["experiment"][i], table["series"][i], table["sample"][i],
             median[k], *ends[k], *learned] for k, i in enumerate(rows)]


if __name__ == "__main__":
    names = {a: [e for e in [*MAIN, *EXTRA] if e not in out] for a, out in LEFT_OUT.items()}
    jobs = [(a, method, [e]) for a in names for method in "DE" for e in names[a]]
    jobs += [(a, "E", list(pair)) for a in WITH_F_AND_G for pair in combinations(names[a], 2)]
    jobs += [(a, "D", [e]) for a in PRIORS for e in [*MAIN, *EXTRA]]
    rows = [row for part in run(one, jobs) for row in part]
    with open("results/repaired.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("analysis method left_out experiment series sample median".split()
                        + [f"p{end:g}" for end in ENDS] + "gain gain_spread offset_spread rhat diverging".split())
        writer.writerows([[f"{v:.5g}" if isinstance(v, float) else v for v in row] for row in rows])
    learned = {(r[0], r[1], r[2]): r[-2:] for r in rows}
    print(f"{len(jobs)} times learned -> results/repaired.csv, largest R-hat {max(r for r, _ in learned.values()):.4f}, "
          f"divergences in {sum(d > 0 for _, d in learned.values())} of {len(learned)}, at most {max(d for _, d in learned.values())} of 16000 steps")
