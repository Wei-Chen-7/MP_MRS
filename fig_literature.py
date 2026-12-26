"""Literature map: which papers tested the error bars of MRS, and on which spectra?

Reads the table in LITERATURE.md and writes figures/literature_map.png.
Run: python fig_literature.py
"""
from pathlib import Path

import matplotlib

matplotlib.rcdefaults()  # ignore the settings of this machine: the same figure everywhere
matplotlib.use("Agg")  # draw into a file, no window needed
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

# Columns of the map: a column of the table, and its two lines of heading
KINDS = {
    "Simulated": ("Simulated spectra", "true content known"),
    "People": ("Real spectra of people", "true content unknown"),
    "Phantoms": ("Real spectra of phantoms", "true content known"),
}
# Rows of the map: a word in the table, and its heading with an explanation
TESTS = {
    "counted": ("Counted", "how often does the error\nbar contain the truth?"),
    "compared": ("Compared", "error bar beside the true\nerror or the spread of repeats"),
    "no test": ("No test", "only the estimates are\ncompared with the truth"),
}
# What to write into the cells that have no paper
EMPTY = {
    ("counted", "People"): "Not possible:\nnobody knows the truth",
    ("counted", "Phantoms"): "No paper found.\nThis is our question.",
    ("no test", "Simulated"): "Many papers,\nnot listed",
    ("no test", "People"): "Many papers,\nnot listed",
}
GAP = ("counted", "Phantoms")  # the cell that we want to fill

INK, GRAY, LIGHT_GRAY, LIGHT_BLUE = "#191919", "#666666", "#f2f2f2", "#cce3fd"


def read_table(path):
    """Return the table of LITERATURE.md as a list of dictionaries, one per paper."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    header = rows[0]
    papers = [dict(zip(header, row, strict=True)) for row in rows[2:]]  # rows[1] holds only dashes
    # A typing error in the table must not drop a paper silently
    for paper in papers:
        for kind in KINDS:
            assert paper[kind] in [*TESTS, "-"], f"unknown word {paper[kind]!r} in line {paper['#']}"
    return papers


def short_name(paper):
    """'[Henry et al. 2011](https://...)' -> 'Henry et al. 2011'"""
    return paper["Paper"].split("]")[0].strip("[")


papers = read_table(HERE / "LITERATURE.md")

fig, ax = plt.subplots(figsize=(10.5, 6.6))
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.99)
ax.set(xlim=(-0.95, 3), ylim=(3, -0.75))  # each cell is 1 x 1, the first row is at the top
ax.axis("off")

bold = dict(weight="bold", color=INK)
small = dict(fontsize=9, va="top", linespacing=1.3)

ax.text(-0.95, -0.64, "Is the truth inside the error bar? "
        "Counted on simulated spectra, no count found on real phantoms", fontsize=11.5, **bold)
ax.text(-0.95, -0.56, f"{len(papers)} papers on MRS from our search on 26 Dec 2026 "
        "(table in LITERATURE.md). A paper can stand in two cells.", color=GRAY, **small)

for column, (title, note) in enumerate(KINDS.values()):
    ax.text(column + 0.02, -0.19, title, fontsize=10.5, **bold)
    ax.text(column + 0.02, -0.13, note, color=GRAY, **small)

for row, (test, (title, note)) in enumerate(TESTS.items()):
    ax.text(-0.95, row + 0.15, title, fontsize=10.5, **bold)
    ax.text(-0.95, row + 0.21, note, color=GRAY, **small)

    for column, kind in enumerate(KINDS):
        names = [short_name(paper) for paper in papers if paper[kind] == test]
        is_gap = (test, kind) == GAP
        color = LIGHT_BLUE if is_gap else LIGHT_GRAY
        ax.add_patch(plt.Rectangle((column + 0.01, row + 0.01), 0.98, 0.98, facecolor=color))
        if names or is_gap:  # the number of papers, and their names beside it
            ax.text(column + 0.06, row + 0.18, len(names), fontsize=19, **bold)
            text = "\n".join(names) or EMPTY[test, kind]
            ax.text(column + 0.27, row + 0.08, text, color=INK, **small)
        else:
            ax.text(column + 0.06, row + 0.08, EMPTY[test, kind], color=GRAY, **small)
        print(f"{test:10s}{kind:11s}{len(names)}")

(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "literature_map.png", dpi=200)
print(f"{len(papers)} papers -> figures/literature_map.png")
