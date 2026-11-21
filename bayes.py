"""Bayesian estimate of the field WITH uncertainty, plus a conventional error bar.

The Poisson log-likelihood of the photon totals y_k for a candidate field B is

    log L(B) = sum_k [ y_k * log(lambda_k(B)) - lambda_k(B) ]  + constant

with lambda_k(B) = n * rate_k(B). We evaluate it on a grid of candidate fields,
multiply by a flat prior over [B_MIN, B_MAX], and normalise. The result is the
posterior probability of each candidate field.

For comparison, `fisher_sigma` gives the conventional (Cramer-Rao / Fisher
information) error bar, which is valid only when the posterior is a single narrow
bump. `gaussian_interval` turns it into an interval estimate +/- z * sigma.
"""

import numpy as np
from simulator import (A_BRIGHT, A_DARK, B_GRID, GAMMA, N_DELAYS, T2_STAR, TAU,
                       rate)


def log_likelihood(y, n_total, t2_assumed=T2_STAR):
    """Poisson log-likelihood on the field grid. Shape (n_trials, grid)."""
    n = n_total / N_DELAYS
    a = rate(B_GRID, t2_assumed).T                       # shape (N_DELAYS, grid)
    return y @ np.log(a) - n * a.sum(axis=0)[None, :]    # the y*log(n) term is constant


def posterior(y, n_total, t2_assumed=T2_STAR):
    """Posterior probability of each grid field (flat prior). Rows sum to 1."""
    ll = log_likelihood(y, n_total, t2_assumed)
    ll = ll - ll.max(axis=1, keepdims=True)
    p = np.exp(ll)
    return p / p.sum(axis=1, keepdims=True)


def summarise(post, level=0.95):
    """Point estimate (MAP), posterior mean/std and a central credible interval."""
    mean = post @ B_GRID
    std = np.sqrt(np.maximum(post @ B_GRID ** 2 - mean ** 2, 0.0))
    cdf = np.cumsum(post, axis=1)
    lo = B_GRID[np.argmax(cdf >= (1 - level) / 2, axis=1)]
    hi = B_GRID[np.argmax(cdf >= 1 - (1 - level) / 2, axis=1)]
    return {"B": B_GRID[np.argmax(post, axis=1)], "mean": mean, "std": std,
            "lo": lo, "hi": hi}


def fisher_sigma(B, n_total, t2=T2_STAR):
    """Conventional error bar: 1 / sqrt(Fisher information), evaluated at field B."""
    n = n_total / N_DELAYS
    B = np.atleast_1d(np.asarray(B, dtype=float))[:, None]
    phase = 2.0 * np.pi * GAMMA * B * TAU
    envelope = np.exp(-(TAU / t2) ** 2)
    lam = n * (A_DARK + (A_BRIGHT - A_DARK) * 0.5 * (1.0 + envelope * np.cos(phase)))
    dlam = (n * (A_BRIGHT - A_DARK) * 0.5 * envelope * (-np.sin(phase))
            * 2.0 * np.pi * GAMMA * TAU)
    info = (dlam ** 2 / lam).sum(axis=1)
    return 1.0 / np.sqrt(info)


def gaussian_interval(estimate, sigma, level=0.95):
    """Interval estimate +/- z * sigma, with z for the stated confidence level."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2.0)
    return estimate - z * sigma, estimate + z * sigma


def coverage(truth, lo, hi):
    """Share of trials whose true field lies inside [lo, hi]."""
    return float(np.mean((truth >= lo) & (truth <= hi)))
