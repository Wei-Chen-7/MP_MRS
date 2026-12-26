"""Stage 1, check 1: can mrs_read.py read every file of all 22 series?

Run: python check_reader.py
Prints one line per series and stops with an error if a file is not as expected.
"""
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="The DICOM readers are highly experimental")
from mrs_read import read_fid

SPECTRA = Path(__file__).parent / "data" / "spectra"

folders = sorted(SPECTRA.glob("*/*/"), key=lambda f: (int(f.parent.name[1:].rstrip("abcd")), str(f)))
print(f"{'series':7s}{'export':22s}{'format':7s}{'files':>5s}{'points':>7s}{'step/ms':>8s}{'f0/MHz':>10s}{'length/s':>9s}")
total = 0
for folder in folders:
    truth = json.loads((folder.parent / "info.json").read_text())["concentrations"]
    rows = []
    for path in sorted(folder.glob("*/MP_EDIT_O*")):
        fid, dt, f0 = read_fid(str(path))
        assert np.all(np.isfinite(fid)) and np.ptp(np.abs(fid)) > 0, f"empty or broken: {path}"
        assert 120 < f0 < 126, f"not a 3 T scanner: {path}"
        assert path.parent.name in truth or folder.parent.name == "E12a", f"no label: {path}"
        rows.append((path.suffix, len(fid), dt * 1e3, round(f0, 2)))
    # In one export every file must have the same format, length and time step
    kinds = {row[:3] for row in rows}
    assert len(kinds) == 1, f"{folder}: {kinds}"
    suffix, n, dt_ms = kinds.pop()
    f0s = sorted({row[3] for row in rows})
    f0_text = f"{f0s[0]:.2f}" if len(f0s) == 1 else f"{f0s[0]:.2f}-{f0s[-1]:.2f}"
    print(f"{folder.parent.name:7s}{folder.name:22s}{suffix:7s}{len(rows):5d}{n:7d}{dt_ms:8.4f}"
          f"{f0_text:>10s}{n * dt_ms / 1e3:9.2f}")
    total += len(rows)
print(f"\n{total} files from {len({f.parent for f in folders})} series: all could be read")
