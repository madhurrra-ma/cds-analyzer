# Throughput model: evaluation

- Trained: 2026-11-29T20:34:22 on 1,512 configurations (data fingerprint `d46c8c7972f3d9b8`)
- Selected model: **Ridge + gradient boosting, Model B (identity + properties)**
- Target: log(throughput in Mops/s). Inputs: algorithm, list size, threads, workload, update rate.
- Error measure: *typical error factor* = median of max(predicted/measured, measured/predicted). 1.10 means a typical prediction is within 10 %.

## Typical error factor by validation scheme (lower is better)

Each column removes every configuration with one value of that input from training and predicts it.

| Model | Selection score | Random 5-fold | Unseen list size | Unseen thread count | Unseen update rate | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|---|
| Ridge + gradient boosting, Model A (identity) | 1.224 | 1.07 | 1.51 | 1.12 | 1.08 | 2.75 | 1.71 |
| **Ridge + gradient boosting, Model B (identity + properties)** | 1.225 | 1.07 | 1.51 | 1.12 | 1.08 | 2.57 | 1.41 |
| Ridge only (log-linear with interactions) | 1.310 | 1.21 | 1.50 | 1.23 | 1.21 | 2.98 | 1.74 |
| Nearest measured configuration (baseline) | 2.458 | 1.20 | 9.65 | 1.46 | 1.06 | 1.56 | 1.09 |
| Random forest, log features and target | 2.463 | 1.04 | 9.67 | 1.47 | 1.05 | 1.56 | 1.08 |
| Gradient boosting, log features and target | 2.492 | 1.05 | 9.73 | 1.49 | 1.07 | 1.56 | 1.09 |
| Random forest, raw inputs and target (earlier notebook) | 2.657 | 1.04 | 10.75 | 1.64 | 1.06 | 1.57 | 1.08 |

Selection score = geometric mean over unseen size, unseen thread count and unseen update rate. It was fixed before looking at results. Random-split accuracy was deliberately not used to choose the model.

## Selected model in detail

| Scheme | Typical error | 90th-percentile error | Within 25 % | Within 2× | R² (log) | R² (raw Mops/s) | Bias |
|---|---|---|---|---|---|---|---|
| Random 5-fold | 1.07× | 1.26× | 89 % | 100 % | 0.996 | 0.925 | 1.00× |
| Unseen list size | 1.51× | 3.08× | 27 % | 75 % | 0.915 | 0.661 | 1.25× |
| Unseen thread count | 1.12× | 1.63× | 74 % | 95 % | 0.984 | 0.945 | 0.98× |
| Unseen update rate | 1.08× | 1.46× | 79 % | 96 % | 0.979 | 0.277 | 0.93× |
| Unseen workload | 2.57× | 101.81× | 11 % | 43 % | -0.103 | -0.381 | 6.10× |
| Unseen algorithm | 1.41× | 1254.78× | 38 % | 67 % | -0.801 | -22.501 | 4.29× |

**Unseen list size, by held-out value:** 64: 1.70×, 1024: 1.34×, 8192: 1.64×

**Unseen thread count, by held-out value:** 1: 1.19×, 2: 1.12×, 4: 1.11×, 8: 1.08×, 16: 1.15×, 24: 1.09×, 32: 1.12×

**Unseen update rate, by held-out value:** 0: 1.23×, 10: 1.22×, 40: 1.05×, 50: 1.05×, 80: 1.05×, 100: 1.08×

## Prediction intervals (split conformal, nominal 90 %)

Interval = predicted × [low factor, high factor]. Factors are conformal quantiles of log(measured/predicted) on held-out configurations of the same kind, with the finite-sample correction. *Measured coverage* tests each held-out group against an interval calibrated on the other groups only; it is the honest estimate of how often the interval contains the truth.

| Kind of query | Interval factors | Measured coverage | Held-out groups | Configurations |
|---|---|---|---|---|
| All input values measured | 0.80× to 1.27× | 90 % | 5 | 1512 |
| Thread count outside measured range | 0.73× to 1.41× | 78 % | 2 | 432 |
| Thread count between measured counts | 0.64× to 1.86× | 82 % | 5 | 1080 |
| Update rate outside measured range | 0.76× to 3.68× | 77 % | 2 | 504 |
| Update rate between measured rates | 0.78× to 1.37× | 85 % | 4 | 1008 |
| List size outside measured range | 0.20× to 1.76× | 82 % | 2 | 1008 |
| List size between measured sizes | 0.78× to 2.04× | not testable (one group) | 1 | 504 |
| New thread count and new update rate together | 0.61× to 2.42× | 90 % | 42 | 1512 |

Coverage below 90 % for a kind means its interval is too narrow for genuinely new values; the app shows the measured coverage next to every interval instead of claiming 90 %.

## SHAP: mean absolute contribution by feature group (log scale)

- list size: 1.60 (a typical factor of 4.98× on throughput)
- algorithm identity: 0.52 (a typical factor of 1.69× on throughput)
- threads: 0.48 (a typical factor of 1.62× on throughput)
- update rate: 0.30 (a typical factor of 1.35× on throughput)
- algorithmic properties: 0.24 (a typical factor of 1.27× on throughput)
- workload: 0.22 (a typical factor of 1.24× on throughput)

## Hardware counters as model inputs: tested, not used

On the laptop data (420 configurations with perf counters), random 5-fold typical error:

- configuration only: 1.13×
- configuration + cycles per operation: 1.11×

Adding the counter changed the error by 2 %. Counters are also measured during the run itself, so they do not exist for a configuration that has not been run yet. For both reasons they are not predictors here; the app uses them to diagnose runs that were measured.

## Limits

- Only three list sizes exist, so each 'unseen size' test rests on two training sizes. More sizes would tighten this.
- The model was chosen using these same held-out tests; with three sizes there is no further untouched test set, so the reported errors are slightly optimistic.
- Algorithmic properties did not improve accuracy for known algorithms (docs/MODEL_COMPARISON.md); for a held-out algorithm they fail when it has a property no other algorithm has. The app therefore predicts only for algorithms in the training data.
- One machine. Absolute throughput does not transfer to other hardware; relative behaviour (speedup, ranking) transfers better.
