"""Stage 4, the very end: the stress set, E2 (wrong pH) and E6 (bad water suppression). Opened once.

Written by Claude. Run: python stress.py   (about 40 minutes, a few seconds if the fits are there)
-> results/fits_stress.csv, results/nuts_stress.csv   the fits, as in fit_all.py and fit_nuts.py
   results/stress.csv                                every 90 % interval
All methods learn from the 11 normal experiments only. Question: do the repaired intervals still hold when
something is wrong that none of these experiments had?
"""
import csv
from pathlib import Path

from parallel import run, run_and_save

import numpy as np

import fit_all
import fit_nuts
import mrs_model as m
from conformal import threshold
from intervals import add_repaired, half_width, method_a, method_b, method_c, read_fits, read_nuts
from repair import ENDS, repair
from samples import STRESS, list_samples
from score_all import write

LEVEL = 0.9


def fit_everything():
    """Least squares, then NUTS, with exactly the same functions as for the normal experiments."""
    rows = run(fit_all.one, [(*s, {}) for s in list_samples(STRESS)])
    write("results/fits_stress.csv", fit_all.HEADER, rows)
    with open("results/fits_stress.csv") as file:
        jobs = list(enumerate(csv.DictReader(file)))
    run_and_save(fit_nuts.one, jobs, "results/nuts_stress.csv", fit_nuts.HEADER)


if __name__ == "__main__":
    if not Path("results/nuts_stress.csv").exists():
        fit_everything()
    normal, new = read_fits(), read_fits("results/fits_stress.csv")
    draws, new_draws = read_nuts(), read_nuts("results/nuts_stress.csv")
    new["draws"] = new_draws["draws"]
    ends = {"A": method_a(new, LEVEL), "B": method_b(new, LEVEL), "C": method_c(new, LEVEL)}

    # D and E: put the new experiments into the table, but leave them out when we learn
    both = {name: np.concatenate([draws[name], new_draws[name]]) for name in draws}
    k = [ENDS.index(50 * (1 + side * LEVEL)) for side in (-1, 1)]
    for method in "DE":
        _, median, e, _ = repair(both, list(STRESS), method == "E")
        ends[method] = e[:, k[0]], e[:, k[1]]

    # F and G: the scores of all 11 normal experiments
    add_repaired(normal, "all 11 experiments")
    gaba = normal["truth"] > 0
    for method, centre, size, new_centre, new_size in (
            ("F", normal["R"], normal["sd_misfit"], new["R"], new["sd_misfit"]),
            ("G", normal["E"]["median"], half_width(normal["E"]), median, (ends["E"][1] - ends["E"][0]) / 2)):
        score = np.abs(normal["truth"] - centre) / size
        stretch = threshold(score[gaba], normal["experiment"][gaba], LEVEL)
        ends[method] = new_centre - stretch * new_size, new_centre + stretch * new_size

    rows, truth = [], new["truth"]
    print("90 % intervals that contain the true R (samples with GABA), and their median width")
    for method, (low, high) in ends.items():
        hit = (low <= truth) & (truth <= high)
        rows += [[method, new["series"][i], new["sample"][i], float(truth[i]), float(low[i]), float(high[i]), int(hit[i])]
                 for i in range(len(truth))]
        parts = [(new["experiment"] == e) & (truth > 0) for e in STRESS]
        print(f"  {method}  " + "   ".join(f"{e}: {hit[p].sum():2d} of {p.sum()}, width {np.median((high - low)[p]):.3f}"
                                         for e, p in zip(STRESS, parts)))
    write("results/stress.csv", "method series sample truth low high hit".split(), rows)
