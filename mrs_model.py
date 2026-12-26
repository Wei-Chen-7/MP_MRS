"""The model s(t), its least-squares fit and the usual error bar.

Written by Claude. Two parts belong to the student, who has not done them yet: the function
signal() and the derivation of the Fisher matrix. exercises/ has an empty version of both.

Units: time in s, widths and shifts in Hz, amplitudes in units of the tallest point of OFF.
"""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.io
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import least_squares

warnings.filterwarnings("ignore", message="The DICOM readers")  # a notice of nibabel
from mrs_read import read_fid

jax.config.update("jax_enable_x64", True)  # JAX computes with 32 bits unless we ask for 64

DATA = Path(__file__).parent / "data"
CENTRE = 3.0  # ppm at frequency zero, as in the basis
WINDOW = (1.8, 4.2)  # ppm, the part of the spectrum that we fit
EMPTY = (-1.5, 0.5)  # ppm, a part without any signal, where we measure the noise
KNOTS = 0.4  # ppm between the knots of the baseline
SPREAD_WIDTH = 0.4  # soft limit: spread of ln(width of a signal / width of NAA)
SPREAD_SHIFT = 1.5  # soft limit: spread of the position of a signal against NAA, in Hz
FILTER = {"E14": 2.5}  # 1/s, the export of E14 was multiplied by exp(-2.5 t), see fig_noise.py

# Creatine has two lines, at 3.03 and 3.91 ppm. Water suppression eats a part of the second one,
# and their distance depends on the temperature. So we treat them as two signals.
SIGNALS = ["NAA", "GABA", "Glu", "Gln", "Cr 3.0", "Cr 3.9"]

# The 21 parameters stand in one vector x
AMP = slice(0, 6)  # a_m = c_m g_m, may be negative, so that an interval can contain zero
WIDTH = 6  # ln(width of the NAA line), width = 1 / (pi T2*)
RATIO = slice(7, 12)  # ln(width / width of NAA) of the other five signals
OWN = slice(12, 17)  # position of the other five signals against NAA
SHIFT = slice(17, 19)  # shift of the whole spectrum, OFF and ON
PHASE = slice(19, 21)  # phase of the whole spectrum, OFF and ON


# ---------------------------------------------------------------- data and basis

def load(series, sample, export=None):
    """OFF and ON of one sample on a common axis: y with shape (2, time), t in s, f0 in MHz."""
    info = json.loads((DATA / "spectra" / series / "info.json").read_text())
    folder = DATA / "spectra" / series / (export or info["dicom_folder"]) / sample
    y = []
    for edit in ("OFF", "ON"):
        fid, dt, f0 = read_fid(str(next(folder.glob(f"MP_EDIT_{edit}.*"))))
        t = dt * np.arange(len(fid))
        y.append(fid * np.exp(2j * np.pi * (4.8 - CENTRE) * f0 * t))  # water, 4.8 ppm, was at zero
    return np.array(y) * np.exp(FILTER.get(series, 0) * t), t, f0


@lru_cache
def simulated_signals():
    """The simulated signals of 1 mM: time axis, and an array (OFF or ON, signal, time)."""
    t = 0.0005 * np.arange(4096)
    both = []
    for edit in ("OFF", "ON"):
        fid = {}
        for m in ("NAA", "GABA", "Glu", "Gln", "Cr"):
            name = f"FIDA2D_{m}_MEGAPRESS_EDIT{edit}_1.00_2000_4096_123.23.mat"
            fid[m] = scipy.io.loadmat(DATA / "basis/fid-a-2d/basis_files" / name)["fid"].ravel()
        # Creatine is a sum of three decaying waves, 1 Hz wide. How big is each one?
        f = (np.array([3.027, 3.913, 6.649]) - CENTRE) * 123.23
        waves = np.exp((2j * np.pi * f - np.pi * 1.0) * t[:, None])
        size = np.linalg.lstsq(waves, fid["Cr"], rcond=None)[0]
        both.append([fid["NAA"], fid["GABA"], fid["Glu"], fid["Gln"],
                     size[0] * waves[:, 0], size[1] * waves[:, 1]])
    return t, np.array(both) / 1e4  # any common factor is fine, this one keeps the a_m near 1


def smooth_curves(ppm):
    """Curves that together can draw any smooth baseline (cubic splines), made orthonormal."""
    n = round((WINDOW[1] - WINDOW[0]) / KNOTS)
    knots = np.r_[[WINDOW[0]] * 3, np.linspace(*WINDOW, n + 1), [WINDOW[1]] * 3]
    return np.linalg.qr(BSpline.design_matrix(np.clip(ppm, *WINDOW), knots, 3).toarray())[0]


def prepare(y, t, f0):
    """Everything the fit needs from one sample, as a dictionary."""
    n = len(t)
    spectrum = np.fft.fft(y, axis=1) / np.sqrt(n)  # with 1/sqrt(n) the noise is as big as in y
    ppm = CENTRE + np.fft.fftfreq(n, t[1]) / f0
    order = np.argsort(ppm)
    # The same number of points for every sample: 2.4 ppm at 123.2 MHz
    points = int((WINDOW[1] - WINDOW[0]) * 123.2 * n * t[1])
    window = order[ppm[order] >= WINDOW[0]][:points]
    # Noise: neighbours differ by noise only, because everything else is smooth here. The
    # difference of two points has twice the variance, and it has a real and an imaginary part.
    empty = order[(ppm[order] > EMPTY[0]) & (ppm[order] < EMPTY[1])]
    noise = np.sqrt(np.mean(np.abs(np.diff(spectrum[:, empty], axis=1)) ** 2) / 4)
    scale = np.abs(spectrum[0, window]).max()
    t_basis, signals = simulated_signals()
    return {"Y": spectrum[:, window] / scale, "ppm": ppm[window], "window": window, "t": t,
            "basis": CubicSpline(t_basis, signals, axis=2)(t), "smooth": smooth_curves(ppm[window]),
            "noise": noise / scale, "f0": f0}


# ---------------------------------------------------------------- the model

def signal(x, basis, t):
    """s(t) without baseline and noise, for OFF and ON."""
    width = jnp.exp(x[WIDTH] + jnp.concatenate([jnp.zeros(1), x[RATIO]]))
    own = jnp.concatenate([jnp.zeros(1), x[OWN]])
    # The simulated lines are already 1 Hz wide, so only the rest is added
    line = jnp.exp((-jnp.pi * (width - 1) + 2j * jnp.pi * own)[:, None] * t)
    s = jnp.sum(x[AMP][:, None] * basis * line, axis=1)
    return s * jnp.exp(1j * (2 * jnp.pi * x[SHIFT][:, None] * t + x[PHASE][:, None]))


@jax.jit
def model(x, d):
    """The model as a spectrum, in the same points as the data d["Y"]."""
    return jnp.fft.fft(signal(x, d["basis"], d["t"]), axis=1)[:, d["window"]] / jnp.sqrt(d["t"].size)


def misfit(x, d):
    """Data minus model, minus the smooth curve that fits the rest best (the baseline)."""
    diff = d["Y"] - model(x, d)
    return diff - (diff @ d["smooth"]) @ d["smooth"].T


@jax.jit
def residuals(x, d):
    """What least squares makes small: the misfit in units of the noise, and the soft limits."""
    diff = misfit(x, d) / d["noise"]
    return jnp.concatenate([diff.real.ravel(), diff.imag.ravel(),
                            x[RATIO] / SPREAD_WIDTH, x[OWN] / SPREAD_SHIFT])


jacobian = jax.jit(jax.jacfwd(residuals))  # the derivative of every residual by every parameter


# ---------------------------------------------------------------- fit and error bars

def first_guess(d, width, offset):
    """Shift from the tallest point (NAA), then size and phase by linear least squares on OFF."""
    x = np.zeros(21)
    x[WIDTH] = np.log(width)
    near_naa = (d["ppm"] > 1.85) & (d["ppm"] < 2.2)
    peak = d["ppm"][near_naa][np.argmax(np.abs(d["Y"][0, near_naa]))]
    x[SHIFT] = (peak - 2.009) * d["f0"] + offset
    lines = np.array([model(jnp.array(x).at[m].set(1.0), d)[0] for m in range(6)])
    size = np.linalg.lstsq(lines.T, d["Y"][0], rcond=None)[0]
    x[PHASE] = np.angle(size[0])
    x[AMP] = np.real(size * np.exp(-1j * x[PHASE][0]))
    return x


def fit(d):
    """Least squares. A single start sometimes ends in a wrong valley, so we try nine first
    guesses, follow the three best ones to the end and keep the lowest. Returns x."""
    guesses = [first_guess(d, width, offset) for width in (1.5, 3, 6) for offset in (-1, 0, 1)]
    guesses.sort(key=lambda x: np.sum(residuals(x, d) ** 2))
    ends = [least_squares(lambda x: np.asarray(residuals(x, d)), guess,
                          jac=lambda x: np.asarray(jacobian(x, d)), x_scale="jac",
                          xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=300) for guess in guesses[:3]]
    return min(ends, key=lambda end: end.cost).x


def noise_from_misfit(x, d):
    """Second estimate of the noise, in units of the first one: is the misfit bigger than noise?"""
    diff = np.asarray(misfit(x, d))
    free = 2 * diff.size - 4 * d["smooth"].shape[1] - 21  # numbers minus fitted parameters
    return np.sqrt(np.sum(np.abs(diff) ** 2) / free) / d["noise"]


def covariance(x, d, factor=1.0):
    """Inverse of the Fisher matrix. factor makes the noise bigger than d["noise"]."""
    J = np.array(jacobian(x, d))
    J[: 4 * len(d["ppm"])] /= factor  # only the data have noise, the soft limits stay
    return np.linalg.inv(J.T @ J)


def ratio(x, cov):
    """R = a_GABA / a_NAA and its standard error."""
    slope = np.zeros(21)
    slope[0], slope[1] = -x[1] / x[0] ** 2, 1 / x[0]  # derivatives of R by a_NAA and a_GABA
    return x[1] / x[0], np.sqrt(slope @ cov @ slope)
