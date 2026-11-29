"""Conformal prediction intervals for log throughput, and an honest test of their coverage.

Method (split conformal on cross-validated residuals):
  * Residual r = log(measured) - log(predicted), taken from held-out predictions of a model that did not
    see the configuration (out-of-fold).
  * For a query of a given kind (all inputs measured, new thread count, new update rate, ...), the interval
    is  predicted * exp([q_lo, q_hi])  where q_lo and q_hi are the conformal quantiles of the residuals of
    the same kind, with the finite-sample correction ceil((n+1)(1 - alpha/2)) / n.

What is and is not guaranteed:
  * For "all inputs measured" queries, residuals come from random folds, which are exchangeable with a new
    query from the same grid, so the nominal 90 % holds approximately.
  * For a new thread count, update rate or list size, residuals are grouped by the held-out value. A new
    value is only exchangeable with those groups by assumption, and there are only 2 to 7 groups. Coverage
    for these kinds is therefore measured, not guaranteed: each held-out group is tested against an interval
    calibrated on the other groups only (leave-one-group-out). That measured coverage is what the app shows.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ALPHA = 0.10


def quantiles(r: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Two-sided conformal quantiles with the finite-sample correction. Infinite if n is too small."""
    r = np.sort(np.asarray(r, float))
    n = len(r)
    k_hi = math.ceil((n + 1) * (1 - alpha / 2))
    k_lo = math.floor((n + 1) * (alpha / 2))
    hi = r[k_hi - 1] if 1 <= k_hi <= n else math.inf
    lo = r[k_lo - 1] if 1 <= k_lo <= n else -math.inf
    return float(lo), float(hi)


def logo_coverage(resid: pd.Series, groups: pd.Series, alpha: float = ALPHA) -> dict:
    """Leave-one-group-out coverage: calibrate on all other groups, test on the held-out one."""
    per = {}
    hits = total = 0
    for g in pd.unique(groups):
        test, cal = resid[groups == g].to_numpy(), resid[groups != g].to_numpy()
        if len(cal) == 0:
            continue
        lo, hi = quantiles(cal, alpha)
        h = int(((test >= lo) & (test <= hi)).sum())
        per[str(g)] = 100 * h / len(test)
        hits += h
        total += len(test)
    return {"coverage_percent": 100 * hits / total if total else float("nan"), "per_group": per,
            "groups": int(len(per)), "testable": len(per) >= 2}


def calibrate(oof: dict, table: pd.DataFrame, group_col: dict, alpha: float = ALPHA) -> dict:
    """Build one band per kind of query from out-of-fold predictions of the deployed model.

    oof[scheme] has columns row, fold, y_log, p_log. group_col maps scheme -> configuration column held out.
    """
    bands = {}

    def add(kind, frame, groups, how):
        r = (frame["y_log"] - frame["p_log"]).reset_index(drop=True)
        g = groups.reset_index(drop=True)
        lo, hi = quantiles(r.to_numpy(), alpha)
        cov = logo_coverage(r, g, alpha)
        bands[kind] = {"lo": lo, "hi": hi, "n": int(len(r)), "n_groups": int(g.nunique()), "how": how,
                       "typical_error_factor": float(np.exp(np.median(np.abs(r)))),
                       "coverage_percent": cov["coverage_percent"], "coverage_per_group": cov["per_group"],
                       "coverage_testable": cov["testable"]}

    if "random" in oof:
        o = oof["random"]
        add("grid", o, o["fold"], "random 5-fold residuals; coverage tested fold by fold")
    for scheme, key in (("unseen_threads", "threads"), ("unseen_update_rate", "update"), ("unseen_size", "size")):
        if scheme not in oof:
            continue
        o = oof[scheme]
        vals = sorted(table[group_col[scheme]].unique())
        edge = {str(vals[0]), str(vals[-1])}
        inner, outer = o[~o["fold"].isin(edge)], o[o["fold"].isin(edge)]
        if len(outer):
            add(f"{key}_extrap", outer, outer["fold"], f"residuals when the smallest or largest {key} value was held out")
        if len(inner):
            add(f"{key}_interp", inner, inner["fold"], f"residuals when an interior {key} value was held out")
    if "unseen_threads_and_update" in oof:
        o = oof["unseen_threads_and_update"]
        add("threads_update_joint", o, o["fold"], "residuals when a thread count and an update rate were held out together")
    return bands


def interval(p_log: float, band: dict) -> tuple[float, float]:
    return math.exp(p_log + band["lo"]), math.exp(p_log + band["hi"])
