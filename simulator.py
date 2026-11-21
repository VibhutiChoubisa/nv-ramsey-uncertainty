"""Simulator for NV-centre Ramsey magnetometry (photon-counting readout).

What is simulated
-----------------
A nitrogen-vacancy (NV) centre in diamond has an electron spin that acts as a
tiny magnetic-field sensor. In a Ramsey experiment the spin is prepared in a
superposition, left to precess for a free-evolution time tau, and then read out
optically. A magnetic field B makes the spin precess at frequency

    f = GAMMA * B                      (GAMMA = 28 MHz per millitesla)

so the probability that the spin is read out as "bright" is

    P(tau) = 0.5 * (1 + exp(-(tau / T2*)^2) * cos(2 * pi * f * tau))

The cosine carries the field information. The Gaussian envelope is the loss of
coherence over the time scale T2*.

The readout is photon counting. Each single attempt ("shot") detects on average
A_BRIGHT photons if the spin is bright and A_DARK photons if it is dark, so one
shot is almost empty. We repeat each delay time n times and add up the photons.
The total at each delay time is Poisson distributed:

    y_k ~ Poisson( n * [ A_DARK + (A_BRIGHT - A_DARK) * P(tau_k) ] )

Units: B in microtesla, tau in microseconds, f in megahertz.

This is a simplified model (see the README for its limitations).
"""

import numpy as np

GAMMA = 0.028        # MHz per microtesla (about 28 GHz per tesla)
A_BRIGHT = 0.030     # mean detected photons per shot, spin bright
A_DARK = 0.021       # mean detected photons per shot, spin dark (about 30% lower)
T2_STAR = 2.0        # coherence time, microseconds

N_DELAYS = 120       # number of free-evolution times
DT = 0.025           # spacing between delay times, microseconds
TAU = DT * np.arange(1, N_DELAYS + 1)      # 0.025 ... 3.0 microseconds

B_MIN, B_MAX = 20.0, 300.0                  # prior range of the field, microtesla
B_GRID = np.arange(B_MIN, B_MAX + 1e-9, 0.05)   # grid used by the estimators


def p_bright(B, t2=T2_STAR):
    """Probability of reading 'bright' at each delay time. Shape (len(B), N_DELAYS)."""
    B = np.atleast_1d(np.asarray(B, dtype=float))[:, None]
    envelope = np.exp(-(TAU / t2) ** 2)
    return 0.5 * (1.0 + envelope * np.cos(2.0 * np.pi * GAMMA * B * TAU))


def rate(B, t2=T2_STAR):
    """Mean detected photons PER SHOT at each delay time. Shape (len(B), N_DELAYS)."""
    return A_DARK + (A_BRIGHT - A_DARK) * p_bright(B, t2)


def simulate(B, n_total, rng, t2=T2_STAR):
    """Photon totals at each delay time for each field value in B.

    n_total is the TOTAL number of shots (the 'photon budget'); it is shared
    equally between the delay times, so each delay time gets n_total / N_DELAYS.
    """
    n = n_total / N_DELAYS
    return rng.poisson(n * rate(B, t2))


def random_fields(n_trials, rng):
    """True fields drawn uniformly from inside the prior range."""
    return rng.uniform(B_MIN + 10.0, B_MAX - 10.0, size=n_trials)
