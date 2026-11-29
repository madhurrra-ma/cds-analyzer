"""SHAP (Shapley) values for the deployed model, computed on its own engineered features.

Values are interventional Shapley values on log throughput, the same quantity the `shap` library
computes with an independent masker: features in a coalition take the query's values, the others take
values from a background sample of training configurations, and the prediction is averaged.

Two levels:
  * `grouped`   exact Shapley over feature groups (list size, threads, update rate, workload,
                algorithm identity, algorithmic properties): at most 2^6 coalitions.
  * `per_feature` permutation-sampled Shapley over every group with each property separate, with a
                Monte Carlo standard error, used to split the properties' contribution among properties.

Caveat shown in the app: algorithmic properties are fixed for each algorithm. Masking a property while
keeping the identity creates combinations that never occur, so the split between "identity" and
"properties" describes how the model distributes credit, not a physical effect.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .features import CONFIG_GROUPS, INPUTS, PROP_NAMES


def feature_groups(columns: list, split_properties: bool = False) -> dict:
    g = {k: [c for c in v if c in columns] for k, v in CONFIG_GROUPS.items()}
    ident = [c for c in columns if c.startswith("is_")]
    if ident:
        g["algorithm identity"] = ident
    props = [c for c in columns if c in PROP_NAMES]
    if props:
        if split_properties:
            g.update({f"property: {p}": [p] for p in props})
        else:
            g["algorithmic properties"] = props
    return {k: v for k, v in g.items() if v}


def _value(model, fq: pd.DataFrame, fb: pd.DataFrame, groups: dict, coalitions: list) -> np.ndarray:
    """Average prediction for each coalition (list of group names fixed to the query)."""
    frames = []
    for S in coalitions:
        f = fb.copy()
        for name in S:
            for c in groups[name]:
                f[c] = fq[c].iloc[0]
        frames.append(f)
    p = model.predict_features(pd.concat(frames, ignore_index=True))
    return p.reshape(len(coalitions), len(fb)).mean(axis=1)


def grouped(model, config: dict, background: pd.DataFrame) -> tuple[dict, float]:
    """Exact Shapley values per group. Returns ({group: contribution to log throughput}, base value)."""
    fq = model.features(pd.DataFrame([config]))
    fb = model.features(background[INPUTS])
    groups = feature_groups(list(fq.columns))
    names = list(groups)
    n = len(names)
    subsets = [s for k in range(n + 1) for s in combinations(range(n), k)]
    v = dict(zip(subsets, _value(model, fq, fb, groups, [[names[i] for i in s] for s in subsets])))
    phi = {}
    for i in range(n):
        tot = 0.0
        for s in subsets:
            if i not in s:
                w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                tot += w * (v[tuple(sorted(s + (i,)))] - v[s])
        phi[names[i]] = float(tot)
    return phi, float(v[()])


def per_feature(model, config: dict, background: pd.DataFrame, n_perm: int = 48, seed: int = 0) -> dict:
    """Permutation-sampled Shapley values with every property separate (antithetic sampling).
    Returns {name: (mean, standard error)}."""
    fq = model.features(pd.DataFrame([config]))
    fb = model.features(background[INPUTS])
    groups = feature_groups(list(fq.columns), split_properties=True)
    names = list(groups)
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm // 2):
        p = list(rng.permutation(len(names)))
        perms += [p, p[::-1]]
    coalitions = []
    for p in perms:
        for k in range(len(p) + 1):
            coalitions.append(frozenset(names[i] for i in p[:k]))
    uniq = list(dict.fromkeys(coalitions))
    vals = dict(zip(uniq, _value(model, fq, fb, groups, [list(c) for c in uniq])))
    contrib = {n: [] for n in names}
    for p in perms:
        for k, i in enumerate(p):
            before = frozenset(names[j] for j in p[:k])
            contrib[names[i]].append(vals[before | {names[i]}] - vals[before])
    return {n: (float(np.mean(c)), float(np.std(c, ddof=1) / np.sqrt(len(c)))) for n, c in contrib.items()}


def global_values(model, sample: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Grouped Shapley values for many configurations (rows) — the data behind a SHAP summary plot."""
    rows = []
    for _, r in sample.iterrows():
        phi, base = grouped(model, r[INPUTS].to_dict(), background)
        rows.append({**{f"input_{k}": r[k] for k in INPUTS}, **phi, "_base": base})
    return pd.DataFrame(rows)


def group_columns(values: pd.DataFrame) -> list:
    return [c for c in values.columns if not c.startswith(("input_", "_"))]


# Backwards-compatible: Shapley over the five raw inputs (used by earlier code and tests).
def shapley(model, x: dict, background: pd.DataFrame) -> tuple[dict, float]:
    n = len(INPUTS)
    subsets = [s for k in range(n + 1) for s in combinations(range(n), k)]
    frames = []
    for s in subsets:
        f = background[INPUTS].copy()
        for i in s:
            f[INPUTS[i]] = x[INPUTS[i]]
        frames.append(f)
    preds = model.predict(pd.concat(frames, ignore_index=True)).reshape(len(subsets), len(background)).mean(axis=1)
    value = dict(zip(subsets, preds))
    phi = {}
    for i in range(n):
        total = 0.0
        for s in subsets:
            if i not in s:
                w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                total += w * (value[tuple(sorted(s + (i,)))] - value[s])
        phi[INPUTS[i]] = float(total)
    return phi, float(value[()])
