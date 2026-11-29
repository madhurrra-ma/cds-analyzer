# Do algorithmic properties improve throughput prediction?

1,512 configurations of the cluster reference dataset. All variants: Ridge trend + gradient-boosted residuals, log(throughput) target unless stated, identical validation folds. Properties are the nine binary features in `docs/ALGORITHM_PROPERTIES.md`, verified in the source.

## Why overlap with the algorithm identity is expected

The 6 algorithms have 6 distinct property vectors, and the matrix [intercept | properties] has rank 6. The properties therefore determine the algorithm exactly: for algorithms present in training they can re-express the identity but cannot add information. They can only matter (a) through regularisation, by letting similar algorithms share coefficients, or (b) for an algorithm absent from training.

## Typical error factor by validation scheme (lower is better)

Typical error factor = median of max(predicted/measured, measured/predicted).

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 1.849 | 1.888 | 1.864 | 1.668 | 5.951 | 2.010 |
| A: configuration + identity (baseline) | 1.070 | 1.121 | 1.082 | 1.511 | 2.747 | 1.710 |
| B: configuration + identity + properties (extended) | 1.071 | 1.121 | 1.083 | 1.515 | 2.569 | 1.411 |
| C: configuration + properties, no identity | 1.070 | 1.121 | 1.084 | 1.504 | 2.564 | 1.219 |
| A with log1p target (earlier notebook's transform) | 1.136 | 1.259 | 1.184 | 3.425 | 2.304 | 1.924 |

### MAE (Mops/s)

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 10.718 | 9.998 | 11.726 | 10.985 | 54.683 | 12.121 |
| A: configuration + identity (baseline) | 2.329 | 2.746 | 7.716 | 11.737 | 60.809 | 11.682 |
| B: configuration + identity + properties (extended) | 2.364 | 2.813 | 7.689 | 11.691 | 35.860 | 92.699 |
| C: configuration + properties, no identity | 2.360 | 2.874 | 7.717 | 11.700 | 31.003 | 79.189 |
| A with log1p target (earlier notebook's transform) | 2.681 | 3.038 | 7.781 | 10.769 | 12.711 | 11.523 |

### RMSE (Mops/s)

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 42.06 | 38.92 | 51.40 | 37.91 | 94.95 | 47.16 |
| A: configuration + identity (baseline) | 14.93 | 12.11 | 46.76 | 31.96 | 116.61 | 45.62 |
| B: configuration + identity + properties (extended) | 14.98 | 12.87 | 46.64 | 31.94 | 64.46 | 265.93 |
| C: configuration + properties, no identity | 15.01 | 12.88 | 46.79 | 32.10 | 54.81 | 240.44 |
| A with log1p target (earlier notebook's transform) | 17.31 | 12.79 | 46.71 | 36.56 | 27.36 | 45.33 |

### MAPE (%)

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 302.4 | 224.2 | 170.0 | 365.2 | 8356.1 | 450.6 |
| A: configuration + identity (baseline) | 10.3 | 19.6 | 14.6 | 83.0 | 4212.1 | 526.5 |
| B: configuration + identity + properties (extended) | 10.2 | 19.5 | 14.7 | 82.7 | 2572.5 | 57390.8 |
| C: configuration + properties, no identity | 10.3 | 19.7 | 14.6 | 82.7 | 2326.4 | 47172.8 |
| A with log1p target (earlier notebook's transform) | 36.8 | 51.8 | 67.0 | 114.6 | 3648.9 | 763.2 |

### R² on log throughput

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 0.766 | 0.799 | 0.792 | 0.734 | -0.577 | 0.722 |
| A: configuration + identity (baseline) | 0.996 | 0.984 | 0.979 | 0.915 | -0.388 | 0.662 |
| B: configuration + identity + properties (extended) | 0.996 | 0.984 | 0.979 | 0.915 | -0.103 | -0.801 |
| C: configuration + properties, no identity | 0.996 | 0.984 | 0.979 | 0.915 | -0.040 | -0.704 |
| A with log1p target (earlier notebook's transform) | -0.332 | -0.503 | -0.132 | -4.662 | -0.267 | 0.483 |

### R² on raw Mops/s

| Feature set | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| D: configuration only | 0.412 | 0.497 | 0.122 | 0.522 | -1.996 | 0.261 |
| A: configuration + identity (baseline) | 0.926 | 0.951 | 0.273 | 0.660 | -3.519 | 0.308 |
| B: configuration + identity + properties (extended) | 0.925 | 0.945 | 0.277 | 0.661 | -0.381 | -22.501 |
| C: configuration + properties, no identity | 0.925 | 0.945 | 0.272 | 0.658 | 0.002 | -18.212 |
| A with log1p target (earlier notebook's transform) | 0.900 | 0.946 | 0.275 | 0.556 | 0.751 | 0.317 |

MAPE and raw-scale RMSE/R² are dominated by a few configurations (MAPE by over-predicted very slow ones, RMSE and raw R² by the fastest ones), so the log-scale measures are the primary ones.

## Paired comparison, Model B minus Model A

Mean difference in absolute log error on the same held-out configurations; negative means B is more accurate. 95 % interval from 2,000 bootstrap resamples of configurations.

| Scheme | Mean difference | 95 % interval | B closer | Identical | Configurations |
|---|---|---|---|---|---|
| Random 5-fold | -0.0016 | -0.0028 to -0.0004 | 53 % | 0 % | 1512 |
| Unseen thread count | -0.0002 | -0.0014 to +0.0011 | 50 % | 0 % | 1512 |
| Unseen update rate | -0.0003 | -0.0016 to +0.0009 | 51 % | 0 % | 1512 |
| Unseen list size | -0.0028 | -0.0043 to -0.0013 | 51 % | 0 % | 1512 |
| Unseen workload | -0.2297 | -0.2415 to -0.2178 | 75 % | 0 % | 1512 |
| Unseen algorithm | +0.7038 | +0.6105 to +0.7963 | 52 % | 0 % | 1512 |

## Held-out algorithm, one fold per algorithm

| Held-out algorithm | A typical error | B typical error | C typical error | A bias | B bias | C bias |
|---|---|---|---|---|---|---|
| LL_COUPLING | 18.14× | 2211.01× | 1860.20× | 17.05× | 1776.32× | 1460.74× |
| LL_HARRIS_OPT | 1.48× | 1.16× | 1.10× | 1.01× | 1.07× | 1.02× |
| LL_LAZY | 1.43× | 1.16× | 1.06× | 0.98× | 1.07× | 1.00× |
| LL_OPTIK | 1.52× | 1.38× | 1.35× | 0.93× | 0.79× | 0.65× |
| LL_OPTIK_GL | 2.39× | 1.70× | 1.58× | 2.19× | 2.27× | 2.13× |
| LL_PUGH | 1.37× | 1.58× | 1.25× | 0.99× | 1.69× | 1.10× |

Bias factor > 1 means the model predicts too high on average. A property that only the held-out algorithm has (for example `search_locks` for LL_COUPLING) never varies in training, so no model can learn its effect.

## Ablation: drop one feature group from Model B

| Variant | Random 5-fold | Unseen thread count | Unseen update rate | Unseen list size |
|---|---|---|---|---|
| Model B (all groups) | 1.071 | 1.121 | 1.083 | 1.515 |
| B without list size | 9.226 | 7.423 | 7.602 | 22.654 |
| B without threads | 1.766 | 1.840 | 1.721 | 1.969 |
| B without update rate | 1.119 | 1.214 | 1.121 | 1.513 |
| B without workload | 1.286 | 1.295 | 1.274 | 1.543 |
| B without identity (= C) | 1.070 | 1.121 | 1.084 | 1.504 |
| B without properties (= A) | 1.070 | 1.121 | 1.082 | 1.511 |

## Ablation: drop one property from Model C (properties are the only algorithm description)

| Dropped property | Random 5-fold | Unseen algorithm |
|---|---|---|
| lock_free | 1.071 | 1.213 |
| global_sync | 1.106 | 1.327 |
| search_locks | 1.070 | 1.442 |
| optimistic_traversal | 1.072 | 1.238 |
| version_validation | 1.070 | 1.175 |
| restart_on_conflict | 1.071 | 1.172 |
| logical_delete | 1.071 | 1.188 |
| helping | 1.071 | 1.213 |
| deferred_reclamation | 1.072 | 1.236 |
| (none dropped) | 1.070 | 1.219 |

With identity absent, dropping a property merges algorithms that differ only in that property, so the random-split error shows which properties are needed to tell the algorithms apart.
