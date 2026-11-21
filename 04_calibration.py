"""Experiment 4: is the uncertainty honest, and is it useful?

Run:  python 04_calibration.py      (takes under a minute)
Saves:
  figures/04a_accuracy_and_coverage_vs_budget.png
  figures/04b_decision_test.png
  figures/04c_calibration_curves.png

(a) Across photon budgets: accuracy and 95% coverage of three approaches.
(b) Decision test: if we ignore the trials the method is least sure about (and, in
    practice, measure them again), are the remaining estimates correct?
(c) Where does honesty break? Calibration curves for the Bayesian posterior with a
    correct model, the Bayesian posterior with a wrong coherence time T2*, and the
    conventional Gaussian error bar.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import plotstyle as ps
from simulator import T2_STAR, random_fields, simulate
from estimators import (TOL, fft_estimate, fraction_correct,
                        least_squares_estimate)
from bayes import (coverage, fisher_sigma, gaussian_interval, posterior,
                   summarise)

ps.apply()
rng = np.random.default_rng(4)

# ---------------------------------------------------------------------
# (a) accuracy and coverage across photon budgets
# ---------------------------------------------------------------------
N_LIST = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]
N_TRIALS = 300
NAMES = ["Bayesian posterior", "Least squares + error bar", "FFT peak + error bar"]
acc = {k: [] for k in NAMES}
cov = {k: [] for k in NAMES}
for n_total in N_LIST:
    B = random_fields(N_TRIALS, rng)
    y = simulate(B, n_total, rng)
    s = summarise(posterior(y, n_total))
    acc[NAMES[0]].append(fraction_correct(s["B"], B) * 100)
    cov[NAMES[0]].append(coverage(B, s["lo"], s["hi"]) * 100)
    for name, est in [(NAMES[1], least_squares_estimate(y, n_total)),
                      (NAMES[2], fft_estimate(y))]:
        lo, hi = gaussian_interval(est, fisher_sigma(est, n_total))
        acc[name].append(fraction_correct(est, B) * 100)
        cov[name].append(coverage(B, lo, hi) * 100)

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
style = {NAMES[0]: (ps.BLUE, "o"), NAMES[1]: (ps.YELLOW, "s"), NAMES[2]: (ps.ORANGE, "^")}
for name in NAMES:
    c, m = style[name]
    a.plot(N_LIST, acc[name], marker=m, color=c, lw=2, label=name)
    b.plot(N_LIST, cov[name], marker=m, color=c, lw=2, label=name)
b.axhline(95, color=ps.INK2, ls="--", lw=1)
b.text(1.1e4, 88.5, "dashed line = ideal 95%", color=ps.INK2, fontsize=8)
for ax in (a, b):
    ax.set_xscale("log")
    ax.set_xlabel("total number of shots (photon budget)")
    ax.grid(color=ps.GRID, lw=0.6)
    ax.set_ylim(0, 103)
a.set_ylabel(f"% of estimates within {TOL:.0f} µT")
a.set_title("Accuracy", loc="left", weight="bold", fontsize=9.5)
a.legend(frameon=False, loc="lower right", fontsize=8.5)
b.set_ylabel("% of trials where the stated 95% interval contains the truth")
b.set_title("Honesty of the stated 95% interval", loc="left", weight="bold",
            fontsize=9.5)
fig.savefig("figures/04a_accuracy_and_coverage_vs_budget.png", dpi=150,
            bbox_inches="tight")
print(f"{'shots':>8} | accuracy %: " + " | ".join(f"{n[:9]:>9}" for n in NAMES)
      + " | coverage %: " + " | ".join(f"{n[:9]:>9}" for n in NAMES))
for i, n_total in enumerate(N_LIST):
    print(f"{n_total:8.0e} |             "
          + " | ".join(f"{acc[n][i]:9.0f}" for n in NAMES) + " |              "
          + " | ".join(f"{cov[n][i]:9.0f}" for n in NAMES))

# ---------------------------------------------------------------------
# (b) decision test at three photon budgets (all shown, none selected)
# ---------------------------------------------------------------------
N_DEC_LIST = [3e4, 1e5, 3e5]
KEEP = np.linspace(0.05, 1.0, 40)
k50 = np.argmin(np.abs(KEEP - 0.5))
dec_colors = [ps.ORANGE, ps.BLUE, ps.AQUA]
n_rep = 5

fig, ax = plt.subplots(figsize=(7.4, 4.6))
for n_dec, col in zip(N_DEC_LIST, dec_colors):
    curve = np.zeros_like(KEEP)
    for _ in range(n_rep):
        B = random_fields(N_TRIALS, rng)
        y = simulate(B, n_dec, rng)
        s = summarise(posterior(y, n_dec))
        correct = np.abs(s["B"] - B) < TOL
        order = np.argsort(s["std"])                     # most certain first
        for k, frac in enumerate(KEEP):
            n_keep = max(1, int(frac * correct.size))
            curve[k] += correct[order[:n_keep]].mean() / n_rep
    ax.plot(KEEP * 100, curve * 100, "o-", color=col, lw=2, ms=4, markevery=4,
            label=f"{n_dec:.0e} shots")
    print(f"(b) at {n_dec:.0e} shots: keep all -> {curve[-1] * 100:3.0f}% correct; "
          f"keep most certain 50% -> {curve[k50] * 100:3.0f}% correct")
ax.set_xlim(0, 100)
ax.set_ylim(0, 102)
ax.set_xlabel("% of trials kept (most certain first)")
ax.set_ylabel(f"% of kept trials within {TOL:.0f} µT")
ax.grid(color=ps.GRID, lw=0.6)
ax.legend(frameon=False, loc="lower left")
ax.set_title("Decision test: set aside the least certain trials",
             loc="left", fontsize=9.5, weight="bold")
fig.savefig("figures/04b_decision_test.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------------
# (c) calibration curves
# ---------------------------------------------------------------------
LEVELS = np.array([0.7, 0.8, 0.9, 0.95, 0.99])
N_CAL = 1e5             # a middle budget, where both failure modes are visible
T2_WRONG = 1.4          # the real coherence time is shorter than the model assumes
n_cal_trials = 1500
calib = {"Bayesian, correct model": np.zeros(len(LEVELS)),
         f"Bayesian, wrong T2* (true {T2_WRONG} µs, assumed {T2_STAR} µs)":
             np.zeros(len(LEVELS)),
         "Conventional Gaussian error bar": np.zeros(len(LEVELS))}
keys = list(calib)

B = random_fields(n_cal_trials, rng)
y_ok = simulate(B, N_CAL, rng)
y_bad = simulate(B, N_CAL, rng, t2=T2_WRONG)
p_ok, p_bad = posterior(y_ok, N_CAL), posterior(y_bad, N_CAL)
est = least_squares_estimate(y_ok, N_CAL)
sig = fisher_sigma(est, N_CAL)
for k, lev in enumerate(LEVELS):
    for key, p in [(keys[0], p_ok), (keys[1], p_bad)]:
        s = summarise(p, level=lev)
        calib[key][k] = coverage(B, s["lo"], s["hi"])
    z = norm.ppf(0.5 + lev / 2)
    calib[keys[2]][k] = coverage(B, est - z * sig, est + z * sig)

fig, ax = plt.subplots(figsize=(7.4, 5))
ax.plot([60, 100], [60, 100], color=ps.INK2, lw=1, ls="--")
cstyle = [(ps.BLUE, "o", "-"), (ps.ORANGE, "s", "-"), (ps.YELLOW, "D", "--")]
for (name, vals), (c, m, ls) in zip(calib.items(), cstyle):
    ax.plot(LEVELS * 100, vals * 100, color=c, marker=m, ms=6, lw=2, ls=ls, label=name)
ax.set_xlim(65, 100)
ax.set_ylim(0, 100)
ax.set_xlabel("Stated confidence of the interval (%)")
ax.set_ylabel("Actual % of trials whose true field is inside")
ax.grid(color=ps.GRID, lw=0.6)
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
ax.text(66, 98, "dashed line = perfectly honest\nabove it = cautious\nbelow it = overconfident",
        color=ps.INK2, fontsize=8, va="top")
ax.set_title(f"Calibration at {N_CAL:.0e} shots", loc="left", weight="bold", fontsize=9.5)
fig.savefig("figures/04c_calibration_curves.png", dpi=150, bbox_inches="tight")
for name, vals in calib.items():
    print(f"(c) {name:<62} 95% interval actually covers {vals[3] * 100:3.0f}%")

# The same wrong-model test at other budgets, for the README table
for n_total in [3e4, 3e5, 1e6]:
    B = random_fields(n_cal_trials, rng)
    for label, t2 in [("correct model", T2_STAR), ("wrong T2*", T2_WRONG)]:
        s = summarise(posterior(simulate(B, n_total, rng, t2=t2), n_total))
        print(f"(c) {n_total:7.0e} shots, {label:<13}: Bayesian 95% interval "
              f"covers {coverage(B, s['lo'], s['hi']) * 100:3.0f}%")
