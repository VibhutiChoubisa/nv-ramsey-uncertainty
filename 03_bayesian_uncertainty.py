"""Experiment 3: the Bayesian posterior, and a conventional error bar beside it.

Run:  python 03_bayesian_uncertainty.py
Saves: figures/03_posterior_vs_gaussian_error_bar.png

Top row:    for one field (150 microtesla) at three photon budgets, the posterior
            probability of each candidate field. With few photons it has several
            bumps (several fields explain the data about equally well). The
            conventional error bar (a single +/- interval around one estimate)
            cannot show this.
Bottom row: over 300 trials, how often each method's stated 95% interval really
            contains the true field.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotstyle as ps
from simulator import B_GRID, random_fields, simulate
from estimators import least_squares_estimate
from bayes import (coverage, fisher_sigma, gaussian_interval, posterior,
                   summarise)

N_SHOW = [1e4, 1e5, 1e6]
N_TRIALS = 300
B_TRUE = 150.0

ps.apply()
rng = np.random.default_rng(3)
fig, axes = plt.subplots(2, 3, figsize=(11.5, 7), layout="constrained")

for col, n_total in enumerate(N_SHOW):
    # --- top: one example --------------------------------------------------
    y = simulate(B_TRUE, n_total, rng)
    post = posterior(y, n_total)
    s = summarise(post)
    est = least_squares_estimate(y, n_total)
    sig = fisher_sigma(est, n_total)
    glo, ghi = gaussian_interval(est, sig)
    ax = axes[0, col]
    ax.fill_between(B_GRID, post[0], color=ps.BLUE, alpha=0.35, lw=0)
    ax.plot(B_GRID, post[0], color=ps.BLUE, lw=1.2, label="Bayesian posterior")
    ax.axvline(B_TRUE, color=ps.ORANGE, lw=1.6, label="true field")
    ax.axvspan(glo[0], ghi[0], color=ps.YELLOW, alpha=0.35, lw=0,
               label="conventional 95% error bar")
    ax.set_xlabel("candidate field B (µT)")
    ax.set_ylabel("posterior probability")
    ax.set_title(f"{n_total:.0e} shots", loc="left", fontsize=9.5, weight="bold")
    ax.set_yticks([])
    if col == 0:
        top_handles = ax.get_legend_handles_labels()   # drawn in the empty corner below

# --- bottom: coverage over many trials -------------------------------------
bay_cov, gau_cov, width = [], [], []
for n_total in N_SHOW:
    B = random_fields(N_TRIALS, rng)
    y = simulate(B, n_total, rng)
    s = summarise(posterior(y, n_total))
    est = least_squares_estimate(y, n_total)
    glo, ghi = gaussian_interval(est, fisher_sigma(est, n_total))
    bay_cov.append(coverage(B, s["lo"], s["hi"]) * 100)
    gau_cov.append(coverage(B, glo, ghi) * 100)
    width.append(np.median(s["hi"] - s["lo"]))
    print(f"{n_total:8.0e} shots: 95% coverage  Bayesian {bay_cov[-1]:3.0f}%   "
          f"conventional {gau_cov[-1]:3.0f}%   "
          f"median Bayesian interval width {width[-1]:6.1f} µT")

pos = np.arange(len(N_SHOW))
ax = axes[1, 0]
ax.bar(pos - 0.19, bay_cov, 0.38, color=ps.BLUE, label="Bayesian credible interval")
ax.bar(pos + 0.19, gau_cov, 0.38, color=ps.YELLOW, label="conventional error bar")
ax.axhline(95, color=ps.INK2, ls="--", lw=1)
ax.text(2.45, 96, "ideal 95%", ha="right", color=ps.INK2, fontsize=8)
ax.set_xticks(pos, [f"{n:.0e}" for n in N_SHOW])
ax.set_xlabel("total shots")
ax.set_ylabel("% of trials where the 95% interval contains the truth")
ax.set_ylim(0, 135)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Is the stated 95% honest?", loc="left", fontsize=9.5, weight="bold")

ax = axes[1, 1]
ax.bar(pos, width, color=ps.AQUA)
ax.set_xticks(pos, [f"{n:.0e}" for n in N_SHOW])
ax.set_xlabel("total shots")
ax.set_ylabel("median width of Bayesian 95% interval (µT)")
ax.set_yscale("log")
ax.set_title("The price of honesty: wide intervals when data are poor",
             loc="left", fontsize=9.5, weight="bold")
axes[1, 2].axis("off")
axes[1, 2].legend(*top_handles, loc="center", frameon=False, fontsize=9,
                  title="Top row: one example trial")
fig.savefig("figures/03_posterior_vs_gaussian_error_bar.png", dpi=150,
            bbox_inches="tight")
