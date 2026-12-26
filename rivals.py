"""Are the repairs worth it? Two simple rivals.

Written by Claude AFTER all results were seen, because the fresh-eyes test asked for it (see the end of
PREREG.md). No method uses it. Run: python rivals.py   (after repair.py) -> results/rivals.csv
"no spectrum"    never looks at the spectrum. Its interval is the middle part of the true ratios of all
                 other experiments. A method that is not better than this one makes no use of the spectrum.
"gain corrected" is B, divided by the typical gain of the other experiments. The error bar gets no extra
                 part for the gain. If this were enough, nobody would need wider intervals.
Both learn from the other experiments only, as D to G do.
"""
import numpy as np

from coverage import difference, score, summary
from intervals import METHODS, method_b
from score_all import tables, write

LEVEL = 0.9


def no_spectrum(table, level):
    """The middle 90 % of the true ratios of all spectra with GABA in the other experiments."""
    low, high = np.empty((2, len(table["truth"])))
    for e in np.unique(table["experiment"]):
        here = table["experiment"] == e
        others = table["truth"][~here & (table["truth"] > 0)]
        low[here], high[here] = np.percentile(others, [50 * (1 - level), 50 * (1 + level)])
    return low, high


def gain_corrected(table, level):
    """B, divided by the median gain of the other experiments. The gain of one experiment: its median of estimate / truth."""
    gaba, names = table["truth"] > 0, np.unique(table["experiment"])
    gain = {e: np.median((table["R"][gaba] / table["truth"][gaba])[table["experiment"][gaba] == e]) for e in names}
    typical = np.array([np.median([gain[other] for other in names if other != e]) for e in table["experiment"]])
    low, high = method_b(table, level)
    return low / typical, high / typical


if __name__ == "__main__":
    lines = []
    for analysis, methods, table in tables():
        if analysis not in ("all 11 experiments", "main set", "without E5"):
            continue
        gaba = table["truth"] > 0
        truth, experiment = table["truth"][gaba], table["experiment"][gaba]
        rivals = {"no spectrum": no_spectrum, "gain corrected": gain_corrected}
        found = {name: [end[gaba] for end in method(table, LEVEL)]
                 for name, method in {**rivals, **{m: METHODS[m] for m in methods}}.items()}
        yardstick = score(*found["no spectrum"], truth, LEVEL)
        for name, (low, high) in found.items():
            s = summary(low, high, truth, experiment, LEVEL)
            minus = difference(score(low, high, truth, LEVEL), yardstick, experiment)
            lines.append([analysis, name, *map(float, s["coverage"]), float(s["width"][0]), float(s["score"][0]), *map(float, minus)])
    write("results/rivals.csv", ("analysis method coverage coverage_low coverage_high width score score_minus_no_spectrum "
                                 "score_minus_no_spectrum_low score_minus_no_spectrum_high").split(), lines)
    print("analysis             90 % interval     coverage (95 % range)    width   score   score - score without a spectrum (95 % range)")
    for a, name, c, c_low, c_high, width, points, minus, minus_low, minus_high in lines:
        print(f"{a:21s}{name:16s} {100 * c:5.1f} % ({100 * c_low:3.0f} to {100 * c_high:3.0f} %)     {width:.3f}   {points:.3f}   "
              f"{minus:+.3f} ({minus_low:+.3f} to {minus_high:+.3f})")
