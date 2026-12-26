"""Read one MRS file of the qyber.black phantoms (tested on all 22 series)."""
import csv
import numpy as np
import pydicom
from nibabel.nicom import csareader


def read_fid(path):
    """Return complex FID, time step in s, spectrometer frequency in MHz.
    Sign convention: higher frequency = higher ppm, for every format."""
    if path.lower().endswith(".csv"):                          # E14, E15
        row = {r[0]: r[1:] for r in csv.reader(open(path)) if r}
        fid = np.array(row["FID_real"], float) + 1j * np.array(row["FID_imag"], float)
        dt = 1 / float(row["Sampling_frequency"][0])
        return fid, dt, float(row["Transmitter_frequency"][0]) / 1e6
    d = pydicom.dcmread(path, force=True)
    if (0x5600, 0x0020) in d:                                  # E16: standard DICOM
        s = np.frombuffer(d[0x5600, 0x0020].value, "<f4")
        dt = 1 / float(d[0x0018, 0x9052].value)
        return s[0::2] + 1j * s[1::2], dt, float(d[0x0018, 0x9098].value)
    s = np.frombuffer(d[0x7fe1, 0x1010].value, "<f4")          # the rest: Siemens .IMA
    tag = csareader.read(d[0x0029, 0x1110].value)["tags"]
    dt = tag["RealDwellTime"]["items"][0] * 1e-9
    f0 = tag["ImagingFrequency"]["items"][0]
    return s[0::2] - 1j * s[1::2], dt, f0                      # minus: conjugate
