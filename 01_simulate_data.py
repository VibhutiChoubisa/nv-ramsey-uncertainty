"""Experiment 1: what Ramsey magnetometry data looks like.

Run:  python 01_simulate_data.py
Saves: figures/01_data_and_photon_budget.png

Top row:    the noise-free Ramsey signal for three different magnetic fields.
            A bigger field makes the signal oscillate faster.
Bottom row: noisy photon totals for ONE field (150 microtesla) at three photon
            budgets. With few shots the oscillation disappears into the noise.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotstyle as ps
from simulator import (A_BRIGHT, A_DARK, GAMMA, N_DELAYS, TAU, p_bright, rate,
                       simulate)

ps.apply()
rng = np.random.default_rng(1)

fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")

# --- top row: different fields, no noise -----------------------------------
for ax, B in zip(axes[0], [50.0, 150.0, 280.0]):
    ax.plot(TAU, p_bright(B)[0], color=ps.BLUE, lw=1.6)
    ax.set_title(f"B = {B:.0f} µT  (precession {GAMMA * B:.1f} MHz)", loc="left",
                 fontsize=9)
    ax.set_xlabel("free-evolution time τ (µs)")
    ax.set_ylabel("probability spin reads 'bright'")
    ax.set_ylim(0, 1)
    ax.grid(color=ps.GRID, lw=0.6)

# --- bottom row: one field, three photon budgets ---------------------------
B_TRUE = 150.0
for ax, n_total in zip(axes[1], [1e4, 1e5, 1e7]):
    y = simulate(B_TRUE, n_total, rng)[0]
    n = n_total / N_DELAYS
    ax.plot(TAU, n * rate(B_TRUE)[0], color=ps.ORANGE, lw=1.6, label="expected")
    ax.plot(TAU, y, "o", color=ps.BLUE, ms=3, label="measured")
    ax.set_title(f"{n_total:.0e} shots in total ({n:.0f} per delay time)",
                 loc="left", fontsize=9)
    ax.set_xlabel("free-evolution time τ (µs)")
    ax.set_ylabel("photons counted")
    ax.grid(color=ps.GRID, lw=0.6)
    if n_total == 1e4:
        ax.legend(frameon=False, fontsize=8)

fig.suptitle("NV-centre Ramsey magnetometry: signal (top) and photon-limited data "
             "(bottom, B = 150 µT)", x=0.01, ha="left", weight="bold", fontsize=11)
fig.savefig("figures/01_data_and_photon_budget.png", dpi=150, bbox_inches="tight")

# --- numbers to understand ---------------------------------------------------
print(f"Mean photons per shot: bright {A_BRIGHT}, dark {A_DARK} "
      f"(contrast {(A_BRIGHT - A_DARK) / A_BRIGHT * 100:.0f}%)")
for n_total in [1e4, 1e5, 1e7]:
    n = n_total / N_DELAYS
    lam = n * (A_BRIGHT + A_DARK) / 2
    amp = n * (A_BRIGHT - A_DARK) / 2
    print(f"{n_total:8.0e} shots: {n:7.0f} per delay, average count {lam:7.1f}, "
          f"signal amplitude {amp:6.2f}, noise (std) {np.sqrt(lam):5.1f}, "
          f"amplitude / noise = {amp / np.sqrt(lam):4.2f}")
