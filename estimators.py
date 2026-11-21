"""Two standard estimators of the magnetic field, with no uncertainty attached.

fft_estimate            find the oscillation frequency with a Fourier transform
least_squares_estimate  find the field whose predicted curve is closest (in the
                        sum-of-squares sense) to the measured counts

Both take y with shape (n_trials, N_DELAYS) and return one field value per trial.
"""

import numpy as np
from simulator import (B_GRID, B_MAX, B_MIN, DT, GAMMA, N_DELAYS, T2_STAR, rate)

TOL = 2.0   # microtesla: an estimate within this of the truth counts as "correct"


def fft_estimate(y):
    """Peak of the (zero-padded) Fourier spectrum, converted from frequency to field."""
    y = y - y.mean(axis=1, keepdims=True)
    n_fft = 1 << 15
    spectrum = np.abs(np.fft.rfft(y, n=n_fft, axis=1))
    freq = np.fft.rfftfreq(n_fft, d=DT)                  # MHz, because DT is in us
    allowed = (freq >= GAMMA * B_MIN) & (freq <= GAMMA * B_MAX)
    peak = np.argmax(np.where(allowed[None, :], spectrum, -1.0), axis=1)
    return freq[peak] / GAMMA


def least_squares_estimate(y, n_total, t2_assumed=T2_STAR):
    """Field on the grid that minimises the sum of squared differences to the data.

    This is the best fit if the noise is assumed Gaussian with equal variance.
    """
    n = n_total / N_DELAYS
    model = n * rate(B_GRID, t2_assumed).T               # shape (N_DELAYS, grid)
    sse = (model ** 2).sum(axis=0)[None, :] - 2.0 * (y @ model)   # constant term dropped
    return B_GRID[np.argmin(sse, axis=1)]


def fraction_correct(estimate, truth, tol=TOL):
    """Share of trials where the estimate is within `tol` microtesla of the truth."""
    return float(np.mean(np.abs(estimate - truth) < tol))
