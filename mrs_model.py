"""The model s(t), its least-squares fit and the usual error bar.

Written by Claude. Two parts belong to the student, who has not done them yet: the function
signal() and the derivation of the Fisher matrix. exercises/ has an empty version of both, and
solutions by Claude.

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
MOST_WIDTH = 1.0  # hard limit of the same ln: no signal is more than 2.7 times wider or narrower
MOST_SHIFT = 4.0  # hard limit in Hz (0.03 ppm). The strong creatine lines never moved more than 3
SPREAD_LINE = 1.0  # soft limit: spread of ln(width / 1 Hz), for the NAA line and for the Gaussian part
FILTER = {"E14": 2.5}  # 1/s, the export of E14 was multiplied by exp(-2.5 t), see fig_noise.py

# Creatine has two lines, at 3.03 and 3.91 ppm. Water suppression eats a part of the second one,
# and their distance depends on the temperature. So we treat them as two signals.
SIGNALS = ["NAA", "GABA", "Glu", "Gln", "Cr 3.0", "Cr 3.9"]

# The 22 parameters stand in one vector x
AMP = slice(0, 6)  # a_m = c_m g_m, may be negative, so that an interval can contain zero
WIDTH = 6  # ln(width in Hz of the NAA line), width = 1 / (pi T2*)
RATIO = slice(7, 12)  # ln(width / width of NAA) of the other five signals
OWN = slice(12, 17)  # position of the other five signals against NAA
SHIFT = slice(17, 19)  # shift of the whole spectrum, OFF and ON
PHASE = slice(19, 21)  # phase of the whole spectrum, OFF and ON
GAUSS = 21  # ln(width in Hz) of the Gaussian part of the line shape, the same for all signals
N = 22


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


def smooth_curves(ppm, distance):
    """Curves that together can draw any smooth baseline (cubic splines), made orthonormal."""
    n = round((WINDOW[1] - WINDOW[0]) / distance)
    knots = np.r_[[WINDOW[0]] * 3, np.linspace(*WINDOW, n + 1), [WINDOW[1]] * 3]
    return np.linalg.qr(BSpline.design_matrix(np.clip(ppm, *WINDOW), knots, 3).toarray())[0]


def prepare(y, t, f0, knots=KNOTS, spread_shift=SPREAD_SHIFT):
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
            "basis": CubicSpline(t_basis, signals, axis=2)(t), "smooth": smooth_curves(ppm[window], knots),
            "noise": noise / scale, "f0": f0,
            "soft": 1 / np.r_[SPREAD_LINE, np.full(5, SPREAD_WIDTH), np.full(5, spread_shift), SPREAD_LINE]}


# ---------------------------------------------------------------- the model

def bend(x, most):
    """Almost x itself as long as x is small, but it never goes beyond the hard limit."""
    return most * jnp.tanh(x / most)


def signal(x, basis, t):
    """s(t) without baseline and noise, for OFF and ON."""
    width = jnp.exp(x[WIDTH] + jnp.concatenate([jnp.zeros(1), bend(x[RATIO], MOST_WIDTH)]))
    own = jnp.concatenate([jnp.zeros(1), bend(x[OWN], MOST_SHIFT)])
    # The simulated lines are already 1 Hz wide, so only the rest is added
    line = jnp.exp((-jnp.pi * (width - 1) + 2j * jnp.pi * own)[:, None] * t)
    # The magnetic field is not the same everywhere in the bottle. This gives the lines a Gaussian part
    gauss = jnp.exp(-((jnp.pi * jnp.exp(x[GAUSS]) * t) ** 2) / (4 * jnp.log(2)))
    s = jnp.sum(x[AMP][:, None] * basis * line, axis=1) * gauss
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
    limits = jnp.concatenate([x[WIDTH : OWN.stop], x[GAUSS:]]) * d["soft"]
    return jnp.concatenate([diff.real.ravel(), diff.imag.ravel(), limits])


jacobian = jax.jit(jax.jacfwd(residuals))  # the derivative of every residual by every parameter


# ---------------------------------------------------------------- fit and error bars

def first_guess(d, width, place):
    """Shift from the tallest point (NAA), then size and phase by linear least squares on OFF.
    width: of all lines, in Hz. place: how far GABA sits beside its simulated place, in Hz."""
    x = np.zeros(N)
    x[WIDTH] = np.log(width)
    x[OWN][0] = place
    near_naa = (d["ppm"] > 1.85) & (d["ppm"] < 2.2)
    peak = d["ppm"][near_naa][np.argmax(np.abs(d["Y"][0, near_naa]))]
    x[SHIFT] = (peak - 2.009) * d["f0"]
    lines = np.array([model(jnp.array(x).at[m].set(1.0), d)[0] for m in range(6)])
    size = np.linalg.lstsq(lines.T, d["Y"][0], rcond=None)[0]
    x[PHASE] = np.angle(size[0])
    x[AMP] = np.real(size * np.exp(-1j * x[PHASE][0]))
    return x


def descend(x, d, stop=1e-8):
    """Walk downhill from x to the nearest valley of the sum of squares."""
    return least_squares(lambda x: np.asarray(residuals(x, d)), x, x_scale="jac",
                         jac=lambda x: np.asarray(jacobian(x, d)), xtol=stop, ftol=stop, gtol=stop)


def fit(d):
    """Least squares. Returns the 22 parameters.

    The simulated signals never fit a real spectrum perfectly, so the misfit is bigger than the
    noise of the empty part. A first fit measures how big it is. From then on the misfit counts in
    units of its own size. Otherwise the soft limits would look too weak beside it.
    There are several valleys, most of all when there is so little GABA that its place is hard to
    see. So we start from nine first guesses and keep the lowest end."""
    x = descend(first_guess(d, 3, 0), d, stop=1e-4).x
    d = {**d, "noise": d["noise"] * noise_from_misfit(x, d)}
    ends = [descend(first_guess(d, width, place), d, stop=1e-5) for width in (1.5, 3, 6) for place in (-3, 0, 3)]
    return descend(min(ends, key=lambda end: end.cost).x, d).x


def noise_from_misfit(x, d):
    """Second estimate of the noise, in units of the first one: is the misfit bigger than noise?"""
    diff = np.asarray(misfit(x, d))
    free = 2 * diff.size - 4 * d["smooth"].shape[1] - N  # numbers minus fitted parameters
    return np.sqrt(np.sum(np.abs(diff) ** 2) / free) / d["noise"]


def covariance(x, d, factor=1.0):
    """Inverse of the Fisher matrix. factor makes the noise bigger than d["noise"]."""
    J = np.array(jacobian(x, d))
    J[: 4 * len(d["ppm"])] /= factor  # only the data have noise, the soft limits stay
    return np.linalg.inv(J.T @ J)


def ratio(x, cov):
    """R = a_GABA / a_NAA and its standard error."""
    slope = np.zeros(N)
    slope[0], slope[1] = -x[1] / x[0] ** 2, 1 / x[0]  # derivatives of R by a_NAA and a_GABA
    return x[1] / x[0], np.sqrt(slope @ cov @ slope)
