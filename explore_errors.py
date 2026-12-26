"""What do the errors look like? Estimate = slope x truth + offset, for each experiment. And could wrong labels be the reason?

Written by Claude AFTER the first coverage was seen (see the end of PREREG.md). It only helps to
understand the result. No method uses it.
Run: python explore_errors.py   -> results/lines.csv
"""
import numpy as np

from intervals import method_b, read_fits
from score_all import write

FITS = {"plan": "fits", "no small shifts": "fits_no_shifts", "knots 0.24 ppm": "fits_knots_0.24", "knots 0.8 ppm": "fits_knots_0.8"}

if __name__ == "__main__":
    rows = []
    for name, path in FITS.items():
        table = read_fits(f"results/{path}.csv")
        for e in dict.fromkeys(table["experiment"]):
            here = table["experiment"] == e
            truth, R = table["truth"][here], table["R"][here]
            if np.ptp(truth) > 0:  # E5 has the same content in every bottle: no line, so no offset
                slope, offset = np.polyfit(truth, R, 1)
                rows.append([name, e, int(here.sum()), float(slope), float(offset),
                             float(np.std(R - slope * truth - offset, ddof=2))])
            else:
                rows.append([name, e, int(here.sum()), float(R.mean() / truth.mean()), "", float(R.std(ddof=1))])
    write("results/lines.csv", "fit experiment spectra slope offset scatter".split(), rows)
    for name in FITS:
        mine = [r for r in rows if r[0] == name]
        slopes, offsets = [r[3] for r in mine], [r[4] for r in mine if r[4] != ""]
        print(f"{name:16s} slope {min(slopes):.2f} to {max(slopes):.2f} (median {np.median(slopes):.2f}), "
              f"offset {min(offsets):+.3f} to {max(offsets):+.3f} (median {np.median(offsets):+.3f})")
        print("   ", "  ".join(f"{r[1]} {r[3]:.2f}" + (f" {r[4]:+.3f}" if r[4] != "" else "") for r in mine))

    # The labels have errors too, up to about 10 % (LOG.md). The kindest case: every label is wrong, always in the direction that helps.
    table = read_fits()
    truth, (low, high) = table["truth"], method_b(table, 0.9)
    for wrong in (0, 0.04, 0.1):
        hit = (low <= (1 + wrong) * truth) & ((1 - wrong) * truth <= high)
        print(f"every label off by {100 * wrong:2.0f} % in the direction that helps: the 90 % interval of B contains the truth "
              f"in {100 * hit[truth > 0].mean():.0f} %")
