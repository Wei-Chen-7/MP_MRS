"""Coverage, width and interval score of every method on the real spectra.

Written by Claude. This is the first script that puts estimates and true values side by side, so
it was run only after PREREG.md was in main.
Run: python score_all.py  -> results/intervals.csv      every interval
                             results/coverage.csv       the summary, with errors from whole experiments
                             results/per_experiment.csv coverage of the 90 % intervals by experiment
                             results/without_gaba.csv   the samples without GABA
"""
import csv
from pathlib import Path

import numpy as np

from coverage import LEVELS, difference, score, summary
from intervals import METHODS, add_repaired, read_fits, read_nuts
from repair import LEFT_OUT, PRIORS, WITH_F_AND_G

# One thing changed in the fit, methods A and B only: name -> file with the fits
CHANGES = {"no small shifts": "fits_no_shifts", "knots 0.24 ppm": "fits_knots_0.24", "knots 0.8 ppm": "fits_knots_0.8"}


def tables():
    """Name of the analysis, the methods that we have results for, and the table of all fits."""
    for name, left_out in LEFT_OUT.items():
        table, methods = read_fits(left_out=left_out), "AB"
        if Path("results/nuts.csv").exists():
            nuts, methods = read_nuts(left_out=left_out), "ABC"
            assert list(nuts["sample"]) == list(table["sample"])  # the same spectra in the same order
            table["draws"] = nuts["draws"]
        if Path("results/repaired.csv").exists():
            add_repaired(table, name)
            methods = "ABCDEFG" if name in WITH_F_AND_G else "ABCDE"
        yield name, methods, table
    for name, path in CHANGES.items():
        yield name, "AB", read_fits(Path("results") / f"{path}.csv")
    for name in PRIORS if Path("results/repaired.csv").exists() else []:
        table = read_fits()
        add_repaired(table, name, "D")
        yield name, "D", table


def write(path, header, rows):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[f"{v:.5g}" if isinstance(v, float) else v for v in row] for row in rows])


def judge(low, high, table, level):
    """All numbers of PREREG.md, section 7, for one method at one level. Only spectra with GABA count."""
    gaba = table["truth"] > 0
    low, high, truth, experiment = low[gaba], high[gaba], table["truth"][gaba], table["experiment"][gaba]
    line = {"spectra": int(gaba.sum())}
    for name, three in summary(low, high, truth, experiment, level).items():
        line |= {f"{name}{end}": float(v) for end, v in zip(("", "_low", "_high"), three)}
    old_low, old_high = METHODS["B"](table, level)
    old = score(old_low[gaba], old_high[gaba], truth, level)
    three = difference(score(low, high, truth, level), old, experiment)
    line |= {f"score_minus_B{end}": float(v) for end, v in zip(("", "_low", "_high"), three)}
    # If a label may be wrong by 10 %, the interval has to touch the range from 0.9 R to 1.1 R
    line["coverage_labels_10_percent_off"] = float(np.mean((low <= 1.1 * truth) & (high >= 0.9 * truth)))
    return line


if __name__ == "__main__":
    lines, every, by_experiment, empty = [], [], [], []
    for analysis, methods, table in tables():
        gaba, truth, experiment = table["truth"] > 0, table["truth"], table["experiment"]
        for method in methods:
            for level in LEVELS:
                low, high = METHODS[method](table, level)
                lines.append({"analysis": analysis, "method": method, "level": level} | judge(low, high, table, level))
                if analysis != "all 11 experiments":
                    continue
                hit = (low <= truth) & (truth <= high)
                every += [[method, level, table["series"][i], table["sample"][i], float(truth[i]), float(low[i]),
                           float(high[i]), int(hit[i])] for i in range(len(truth))]
                if level == 0.9:
                    by_experiment += [[method, e, int((gaba & (experiment == e)).sum()), int(hit[gaba & (experiment == e)].sum())]
                                      for e in dict.fromkeys(experiment)]
                    empty += [[method, table["series"][i], table["sample"][i], float(low[i]), float(high[i]), int(hit[i])]
                              for i in np.flatnonzero(~gaba)]
    write("results/coverage.csv", list(lines[0]), [list(line.values()) for line in lines])
    write("results/intervals.csv", "method level series sample truth low high hit".split(), every)
    write("results/per_experiment.csv", "method experiment spectra hits".split(), by_experiment)
    write("results/without_gaba.csv", "method series sample low upper_limit contains_zero".split(), empty)

    print("analysis              method  level   coverage (95 % range)     width   score   score - score of B (95 % range)")
    for r in lines:
        if r["level"] == 0.9 or r["analysis"] == "all 11 experiments":
            print(f"{r['analysis']:22s}{r['method']:7s}{100 * r['level']:3.0f} %   {100 * r['coverage']:5.1f} % "
                  f"({100 * r['coverage_low']:3.0f} to {100 * r['coverage_high']:3.0f} %)    {r['width']:.3f}   {r['score']:.3f}   "
                  f"{r['score_minus_B']:+.3f} ({r['score_minus_B_low']:+.3f} to {r['score_minus_B_high']:+.3f})")
    print("samples without GABA, 90 % intervals that contain 0:",
          ", ".join(f"{m} {sum(r[5] for r in empty if r[0] == m)} of {sum(r[0] == m for r in empty)}"
                    for m in dict.fromkeys(r[0] for r in empty)))
