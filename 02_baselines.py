"""Experiment 2: how well do the two standard estimators work?

Run:  python 02_baselines.py
Saves: figures/02_baselines_vs_photon_budget.png

For each photon budget we draw 300 random true fields, simulate data, estimate the
field, and report (a) the share of estimates within 2 microtesla of the truth and
(b) the median absolute error. The Cramer-Rao bound (the best a well-behaved
estimator can do when the data are informative enough) is shown for reference.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotstyle as ps
from simulator import random_fields, simulate
from estimators import (TOL, fft_estimate, fraction_correct,
                        least_squares_estimate)
from bayes import fisher_sigma

N_LIST = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]
N_TRIALS = 300

ps.apply()
rng = np.random.default_rng(2)
ok = {"FFT peak": [], "Least squares": []}
med = {"FFT peak": [], "Least squares": []}
crb = []

print(f"{'shots':>8} {'FFT correct':>12} {'LS correct':>11} {'FFT med err':>12} "
      f"{'LS med err':>11} {'CRB (µT)':>9}")
for n_total in N_LIST:
    B = random_fields(N_TRIALS, rng)
    y = simulate(B, n_total, rng)
    est = {"FFT peak": fft_estimate(y),
           "Least squares": least_squares_estimate(y, n_total)}
    for name, e in est.items():
        ok[name].append(fraction_correct(e, B) * 100)
        med[name].append(np.median(np.abs(e - B)))
    crb.append(np.median(fisher_sigma(B, n_total)))
    print(f"{n_total:8.0e} {ok['FFT peak'][-1]:11.0f}% {ok['Least squares'][-1]:10.0f}% "
          f"{med['FFT peak'][-1]:12.2f} {med['Least squares'][-1]:11.2f} {crb[-1]:9.2f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colors = {"FFT peak": ps.ORANGE, "Least squares": ps.BLUE}
for name in ok:
    a.plot(N_LIST, ok[name], "o-", color=colors[name], lw=2, label=name)
    b.plot(N_LIST, med[name], "o-", color=colors[name], lw=2, label=name)
# For a Gaussian error with standard deviation sigma, the MEDIAN absolute error is
# 0.6745 * sigma, so that is the like-for-like value to compare with.
b.plot(N_LIST, 0.6745 * np.array(crb), "--", color=ps.INK2, lw=1.4,
       label="Cramér-Rao bound (as median error, 0.67σ)")
for ax in (a, b):
    ax.set_xscale("log")
    ax.set_xlabel("total number of shots (photon budget)")
    ax.grid(color=ps.GRID, lw=0.6)
a.set_ylabel(f"% of estimates within {TOL:.0f} µT of the truth")
a.set_ylim(0, 102)
a.set_title("Does the estimator find the right field?", loc="left",
            weight="bold", fontsize=9.5)
a.legend(frameon=False, loc="lower right")
b.set_yscale("log")
b.set_ylabel("median absolute error (µT)")
b.set_title("How large is the error?", loc="left", weight="bold", fontsize=9.5)
b.legend(frameon=False)
fig.savefig("figures/02_baselines_vs_photon_budget.png", dpi=150,
            bbox_inches="tight")
