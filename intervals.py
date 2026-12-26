"""From the fits to the intervals: the methods A to G of PREREG.md, section 6.

Written by Claude. Every method is a function. It takes the table of all fits and a level, and gives
the lower and the upper end of the interval for every spectrum.
"""
import csv

import numpy as np
from scipy.stats import norm

from conformal import threshold
from samples import true_ratio


# ---------------------------------------------------------------- the tables

def columns(path, text, numbers, keep=lambda row: True):
    """Read some columns of a table. text and numbers are lists of names."""
    with open(path) as file:
        rows = [r for r in csv.DictReader(file) if keep(r)]
    return ({name: np.array([r[name] for r in rows]) for name in text}
            | {name: np.array([float(r[name]) for r in rows]) for name in numbers})


NAMES = ["experiment", "series", "sample"]


def read_fits(path="results/fits.csv", left_out=()):
    """The least-squares fits, and beside them the true R of every spectrum."""
    table = columns(path, NAMES, ["R", "sd_empty", "sd_misfit"], lambda r: r["experiment"] not in left_out)
    table["truth"] = np.array([true_ratio(*name) for name in zip(table["series"], table["sample"])])
    return table


def read_nuts(path="results/nuts.csv", left_out=()):
    """The NUTS fits: mean, sd and 100 equally likely values of rho = a_GABA / a_NAA, and the true R."""
    values = [f"q{k}" for k in range(100)]
    table = columns(path, NAMES, ["mean", "sd", *values], lambda r: r["experiment"] not in left_out)
    table["draws"] = np.column_stack([table.pop(v) for v in values])
    table["truth"] = np.array([true_ratio(*name) for name in zip(table["series"], table["sample"])])
    return table


def half_width(repaired):
    """Half the width of the 90 % interval of method E, the ruler of method G."""
    return (repaired["p95"] - repaired["p5"]) / 2


def partner(pair, experiment):
    """The other experiment of a pair such as E1+E11."""
    a, b = pair.split("+")
    return b if experiment == a else a


def add_repaired(table, analysis, methods="DE", path="results/repaired.csv"):
    """Add the results of repair.py: table["D"], table["E"], and the scores for method G."""
    ends = ["median", "p25", "p75", "p10", "p90", "p5", "p95"]
    for method in methods:
        one = columns(path, [*NAMES, "left_out"], ends, lambda r: r["analysis"] == analysis and r["method"] == method
                      and "+" not in r["left_out"])
        where = {name: k for k, name in enumerate(zip(one["series"], one["sample"]))}
        order = [where[name] for name in zip(table["series"], table["sample"])]
        table[method] = {name: one[name][order] for name in ends}
    # Two experiments left out: one is tested, the other one gives the scores
    two = columns(path, [*NAMES, "left_out"], ["median", "p5", "p95"],
                  lambda r: r["analysis"] == analysis and "+" in r["left_out"])
    truth = np.array([true_ratio(*name) for name in zip(two["series"], two["sample"])])
    table["pairs"] = {"tested": np.array([partner(*names) for names in zip(two["left_out"], two["experiment"])]),
                      "experiment": two["experiment"], "truth": truth, "score": np.abs(truth - two["median"]) / half_width(two)}


# ---------------------------------------------------------------- the methods

def around(centre, sd, level):
    """The interval centre +- z sd, with z = 1.645 for 90 %."""
    z = norm.ppf((1 + level) / 2)
    return centre - z * sd, centre + z * sd


def method_a(table, level):
    """Least squares, noise from the empty part of the spectrum."""
    return around(table["R"], table["sd_empty"], level)


def method_b(table, level):
    """Least squares, noise from the misfit."""
    return around(table["R"], table["sd_misfit"], level)


def method_c(table, level):
    """NUTS: the middle part of the posterior."""
    # hazen: the 100 values are the middles of 100 equal slices
    return np.percentile(table["draws"], [50 * (1 - level), 50 * (1 + level)], axis=1, method="hazen")


def method_d(table, level):
    """C with an uncertain gain, learned from the other experiments."""
    return table["D"][f"p{50 * (1 - level):.0f}"], table["D"][f"p{50 * (1 + level):.0f}"]


def method_e(table, level):
    """D with an uncertain offset, learned from the other experiments."""
    return table["E"][f"p{50 * (1 - level):.0f}"], table["E"][f"p{50 * (1 + level):.0f}"]


def method_f(table, level):
    """B, stretched with the conformal method for groups."""
    score = np.abs(table["truth"] - table["R"]) / table["sd_misfit"]
    stretch = np.empty(len(score))
    for e in np.unique(table["experiment"]):
        others = (table["experiment"] != e) & (table["truth"] > 0)
        stretch[table["experiment"] == e] = threshold(score[others], table["experiment"][others], level)
    return table["R"] - stretch * table["sd_misfit"], table["R"] + stretch * table["sd_misfit"]


def method_g(table, level):
    """E, stretched in the same way. Its scores were learned without the tested experiment."""
    pairs, stretch = table["pairs"], np.empty(len(table["truth"]))
    for e in np.unique(table["experiment"]):
        others = (pairs["tested"] == e) & (pairs["truth"] > 0)
        stretch[table["experiment"] == e] = threshold(pairs["score"][others], pairs["experiment"][others], level)
    centre, half = table["E"]["median"], stretch * half_width(table["E"])
    return centre - half, centre + half


METHODS = {"A": method_a, "B": method_b, "C": method_c, "D": method_d, "E": method_e, "F": method_f, "G": method_g}
