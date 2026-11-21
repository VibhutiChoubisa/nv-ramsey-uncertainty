# How honest are the error bars of a photon-limited quantum magnetometer?

A simulation study of estimating a magnetic field from the photon counts of a
nitrogen-vacancy (NV) centre sensor, and of whether the stated uncertainty can be
trusted when the photon budget is small.

An NV centre in diamond is a quantum sensor: its electron spin precesses at a
frequency set by the magnetic field, and the spin state is read out optically.
Each readout attempt ("shot") detects only about 0.03 photons, so the field has to
be inferred from a very small number of Poisson-distributed counts. This project
simulates that data, compares standard estimators with a Bayesian one, and asks
whether the uncertainty each method reports is *calibrated* (honest) and *useful*.

It is a companion to my study of calibrated uncertainty in single-photon LiDAR
([spl-uncertainty-lidar](https://github.com/VibhutiChoubisa/spl-uncertainty-lidar)):
the sensor is different, but the problem has the same shape, namely sparse Poisson
data, a physical forward model, and a question of how far the uncertainty can be
trusted.

## Key findings

All results are simulated. Each number is from 300 to 1500 random true fields per
setting, so expect a few percentage points of variation with the random seed.

1. **At small photon budgets no estimator finds the field reliably.** With 10,000
   shots in total, only about 12% of estimates are within 2 µT of the truth; with
   100,000 shots about 76%; with 300,000 shots or more nearly all.
2. **Conventional error bars become badly overconfident when data are poor, and a
   Bayesian posterior does not.** The stated 95% intervals contain the true field
   in only 24% of trials at 10,000 shots and 54% at 30,000 (least squares with a
   Fisher-information error bar), against 94% to 100% for the Bayesian credible
   interval. The reason is visible in the posterior: with few photons several
   fields explain the data about equally well, and a single ± interval cannot
   express that.
3. **The honesty has a price.** At 10,000 shots the Bayesian 95% interval is about
   250 µT wide, nearly the whole 280 µT prior range. It is honest because it says
   the data barely constrain the field.
4. **The uncertainty is useful for decisions.** Setting aside the 50% of trials the
   posterior is least sure about raises the share of correct estimates from 79% to
   87% at 100,000 shots, and from 36% to 48% at 30,000 shots.
5. **A wrong sensor model also causes overconfidence.** If the true coherence time
   T2* is 1.4 µs but the model assumes 2.0 µs, the Bayesian 95% interval covers the
   truth in 86% to 88% of trials at budgets of 100,000 shots or more (against 94% to
   96% with the correct model). At 30,000 shots the effect is hidden because the
   intervals are already very wide.

| Total shots | Accuracy (% within 2 µT): Bayes / least squares / FFT | 95% coverage: Bayes / least squares / FFT |
|---|---|---|
| 1e4 | 12 / 11 / 3 | 100 / 24 / 14 |
| 3e4 | 36 / 35 / 16 | 97 / 54 / 30 |
| 1e5 | 76 / 77 / 41 | 94 / 86 / 54 |
| 3e5 | 98 / 99 / 76 | 94 / 94 / 68 |
| 1e6 | 100 / 100 / 96 | 97 / 96 / 70 |
| 1e7 | 100 / 100 / 100 | 95 / 96 / 59 |

The "error bar" for the least-squares and FFT estimators is the Cramér-Rao
(Fisher-information) bar, which is the best a well-behaved estimator could achieve.
The FFT estimator is less efficient, so its coverage is low even with plenty of
photons. That column compares a method against a bar that was not designed for it,
and should be read with that in mind.

## Figures

**1. The data.** The Ramsey signal for three fields, and the same field measured at
three photon budgets. With few shots the oscillation disappears into the noise.

![data](figures/01_data_and_photon_budget.png)

**2. Standard estimators.** How often the Fourier and least-squares estimates find
the right field, and how large the error is compared with the Cramér-Rao bound.

![baselines](figures/02_baselines_vs_photon_budget.png)

**3. Posterior against error bar.** The top row is one example trial for each
budget. At 10,000 shots the posterior has many bumps; in this particular trial the
estimate happened to land on the right one, but over 300 trials the conventional
error bar contains the truth only about a quarter of the time (bottom left).

![posterior](figures/03_posterior_vs_gaussian_error_bar.png)

**4a. Accuracy and coverage across photon budgets.**

![budget](figures/04a_accuracy_and_coverage_vs_budget.png)

**4b. Decision test.** Dropping the least certain trials improves the correctness of
what remains, most clearly at moderate budgets.

![decision](figures/04b_decision_test.png)

**4c. Calibration curves.** The Bayesian posterior with a correct model follows the
ideal line. A wrong coherence time and the conventional Gaussian error bar fall below
it.

![calibration](figures/04c_calibration_curves.png)

## Method

**Simulation (`simulator.py`).** The probability that the spin reads "bright" after
a free-evolution time τ in a magnetic field B is

    P(τ) = 0.5 · (1 + exp(-(τ / T2*)²) · cos(2π · γ B · τ))

with γ = 28 MHz per millitesla and T2* = 2 µs. The mean number of detected photons
per shot is 0.021 + 0.009 · P(τ) (0.030 for a bright spin, 0.021 for a dark one),
and the photon total at each of 120 delay times between 0.025 and 3 µs is drawn from
a Poisson distribution. The total photon budget is shared equally among the delay
times.

**Estimators.**
- *FFT peak* (`estimators.py`): the strongest frequency in the Fourier spectrum of
  the counts, converted to a field.
- *Least squares* (`estimators.py`): the field on a fine grid whose predicted curve
  is closest to the data in the sum-of-squares sense (the best fit for Gaussian
  noise).
- *Bayesian posterior* (`bayes.py`): the Poisson likelihood evaluated on the same
  grid, combined with a flat prior between 20 and 300 µT. It gives a most probable
  field, a posterior standard deviation and a central credible interval.
- *Conventional error bar* (`bayes.py`): 1.96 divided by the square root of the
  Fisher information, evaluated at the estimate.

**Evaluation (`04_calibration.py`).**
- *Accuracy*: share of estimates within 2 µT of the true field.
- *Coverage*: share of trials where the true field lies inside the stated interval.
  For an honest 95% interval this should be about 95%.
- *Decision test*: accuracy of the trials kept when the least certain are set aside.

## How to run

```bash
pip install -r requirements.txt
python 01_simulate_data.py
python 02_baselines.py
python 03_bayesian_uncertainty.py
python 04_calibration.py        # under a minute
```

Figures are saved in `figures/`. Random seeds are fixed, so results repeat exactly.

## Limitations

- **Simulated data only.** No real NV-centre measurements were used.
- **A simplified sensor model.** A single precession frequency, a Gaussian coherence
  envelope, a known coherence time, and known bright and dark photon rates. Real
  devices have more effects, including nuclear-spin structure, readout and
  initialisation errors, drift and non-Gaussian noise.
- **A fixed measurement plan.** The delay times and the shot budget per delay are
  fixed in advance. Adaptive schemes, which choose the next measurement from the
  current posterior, are known to do better.
- **A flat prior over 20 to 300 µT.** The honest-but-wide intervals at low budgets
  partly reflect this wide prior.
- **Choices made while exploring.** The photon budgets, the 2 µT tolerance and the
  budget at which the calibration curves are drawn (100,000 shots) were set after
  trial runs. The decision test and the wrong-model test are therefore reported at
  several budgets, in the figures and in the tables above, and not only where the
  effect is largest.
- **Comparisons are against one kind of error bar.** The conventional bar here is the
  Fisher-information bar. Other uncertainty estimates, such as bootstrap intervals,
  were not tested.

## Next steps

- **Adaptive measurement.** Choose each new delay time, or spend extra shots, where
  the posterior is widest, so the sensor "asks for more data" exactly when it is
  unsure.
- **Realistic noise.** Add readout and dephasing noise, and test calibration under
  drift.
- **Real data.** Run the same checks on measured NV-centre data.
- **Learned estimators.** Test whether a neural network trained on this simulator
  keeps calibrated uncertainty, using the same coverage checks.

## Author

Vibhuti Choubisa, MSc Machine Learning and Deep Learning, University of Strathclyde.
