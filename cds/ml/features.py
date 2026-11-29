"""Turn a configuration table into model inputs.

Inputs are the five things a user chooses before running a benchmark. Nothing measured during a run
(throughput of other thread counts, hardware counters) is used, so a prediction never depends on
information that would not exist for a new configuration.

Feature groups (each can be switched off for ablation):
  config     log2 list size, log2 threads, update fraction, read-only flag, skewed flag
  identity   one-hot algorithm name
  properties binary algorithmic properties verified in the source (cds/algo_properties.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import algo_properties as ap

INPUTS = ["algorithm", "initial_size", "threads", "workload", "update_rate"]
NUMERIC = ["log2_size", "log2_threads", "update_frac", "read_only", "skewed"]
PROP_NAMES = list(ap.FEATURES)
PROPERTIES = {a: ap.features_of(a) for a in ap.ALGORITHMS}

# Groups of engineered columns, used for ablation and for grouped SHAP values.
CONFIG_GROUPS = {"list size": ["log2_size"], "threads": ["log2_threads"],
                 "update rate": ["update_frac", "read_only"], "workload": ["skewed"]}


def config_table(agg: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration with the mean throughput. Repetitions are averaged first,
    so the same configuration can never be in both the training and the test part."""
    t = agg[INPUTS + ["mops"]].copy()
    t = t[(t["mops"] > 0) & np.isfinite(t["mops"])]
    return t.reset_index(drop=True)


def base(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric configuration plus algorithmic properties.

    log2 of size and threads: throughput changes by ratios, so doubling the list from 64 to 128 matters
    as much as from 4096 to 8192. read_only: a run with 0 % updates has no writers at all.
    """
    out = pd.DataFrame(index=X.index)
    out["log2_size"] = np.log2(X["initial_size"].astype(float))
    out["log2_threads"] = np.log2(X["threads"].astype(float))
    out["update_frac"] = X["update_rate"].astype(float) / 100.0
    out["read_only"] = (X["update_rate"].astype(float) == 0).astype(float)
    out["skewed"] = (X["workload"].astype(float) == 2).astype(float)
    props = [ap.features_of(a) for a in X["algorithm"]]
    for p in PROP_NAMES:
        out[p] = [float(d[p]) for d in props]
    return out


def transform(X: pd.DataFrame, algos: list, identity: bool = True, properties: bool = True,
              drop: tuple = ()) -> pd.DataFrame:
    """Engineered feature frame. Column order is fixed: config, properties, identity."""
    b = base(X)
    cols = list(NUMERIC) + (PROP_NAMES if properties else [])
    F = b[cols].copy()
    if identity:
        for a in algos:
            F[f"is_{a}"] = (X["algorithm"].to_numpy() == a).astype(float)
    for c in drop:  # ablation: a dropped column becomes a constant, so the model cannot use it
        if c in F.columns:
            F[c] = 0.0
    return F
