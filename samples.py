"""Which spectra we use, and what is really in the bottles."""
import json
from pathlib import Path

SPECTRA = Path(__file__).parent / "data" / "spectra"

# experiment: its series. The unit is the experiment, because its spectra are not independent.
MAIN = {"E1": ["E1"], "E3": ["E3"], "E4": ["E4a", "E4b", "E4c", "E4d"], "E7": ["E7"], "E8": ["E8"],
        "E9": ["E9a", "E9b"], "E11": ["E11"], "E14": ["E14"]}
EXTRA = {"E5": ["E5a", "E5b"], "E10": ["E10"], "E16": ["E16"]}
STRESS = {"E2": ["E2"], "E6": ["E6"]}  # opened once, at the very end


def content(series):
    """The true concentrations in mM of every sample, as written in info.json."""
    return json.loads((SPECTRA / series / "info.json").read_text())["concentrations"]


def list_samples(experiments):
    """(experiment, series, sample) for every spectrum. Without NAA there is no ratio: left out."""
    return [(experiment, one, sample) for experiment, series in experiments.items() for one in series
            for sample, c in content(one).items() if c.get("n-acetylaspartate", 0) > 0]


def true_ratio(series, sample):
    """R = c_GABA / c_NAA. A metabolite that is not in the list has the concentration 0."""
    c = content(series)[sample]
    return c.get("gaba", 0) / c["n-acetylaspartate"]
