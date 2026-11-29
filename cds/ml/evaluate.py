"""Validation schemes and metrics.

Throughput spans almost five orders of magnitude, so errors are measured as ratios:
a prediction of 2 for a true 1 is as wrong as 0.5 for a true 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .features import INPUTS

# Held-out-group schemes: every configuration with that value is removed from training.
GROUP_SCHEMES = {
    "unseen_size": "initial_size",
    "unseen_threads": "threads",
    "unseen_update_rate": "update_rate",
    "unseen_algorithm": "algorithm",
    "unseen_workload": "workload",
}
SELECTION_SCHEMES = ["unseen_size", "unseen_threads", "unseen_update_rate"]


def metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    err = p_log - y_log
    y, p = np.exp(y_log), np.exp(p_log)
    ss = ((y - y.mean()) ** 2).sum()
    ssl = ((y_log - y_log.mean()) ** 2).sum()
    return {
        "typical_error_factor": float(np.exp(np.median(np.abs(err)))),   # 1.10 = typically within 10 %
        "p90_error_factor": float(np.exp(np.quantile(np.abs(err), 0.9))),
        "within_25_percent": float(100 * (np.abs(err) <= np.log(1.25)).mean()),
        "within_factor_2": float(100 * (np.abs(err) <= np.log(2)).mean()),
        "r2_log": float(1 - (err ** 2).sum() / ssl) if ssl > 0 else float("nan"),
        "r2_raw": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan"),
        "mae_mops": float(np.abs(y - p).mean()),
        "rmse_mops": float(np.sqrt(((y - p) ** 2).mean())),
        "mape_percent": float(100 * (np.abs(y - p) / y).mean()),
        "mae_log": float(np.abs(err).mean()),
        "bias_factor": float(np.exp(err.mean())),                           # >1 = predicts too high
        "n": int(len(err)),
    }


def folds(table: pd.DataFrame, scheme: str, seed: int = 42):
    """Yield (name, train_index, test_index)."""
    if scheme == "unseen_threads_and_update":
        # Both inputs new at once: train without thread count t AND without update rate u, test on (t, u).
        for t in sorted(table["threads"].unique()):
            for u in sorted(table["update_rate"].unique()):
                te = ((table["threads"] == t) & (table["update_rate"] == u)).to_numpy()
                tr = ((table["threads"] != t) & (table["update_rate"] != u)).to_numpy()
                if te.any():
                    yield f"{t}|{u}", np.where(tr)[0], np.where(te)[0]
        return
    if scheme == "random":
        for i, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(table)):
            yield f"fold {i + 1}", tr, te
    else:
        col = GROUP_SCHEMES[scheme]
        values = sorted(table[col].unique())
        if len(values) < 2:
            return
        for v in values:
            mask = (table[col] == v).to_numpy()
            yield str(v), np.where(~mask)[0], np.where(mask)[0]


def out_of_fold(make_model, table: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Predictions for every configuration from a model that did not see it."""
    X, y = table[INPUTS], np.log(table["mops"].to_numpy())
    rows = []
    for name, tr, te in folds(table, scheme):
        model = make_model().fit(X.iloc[tr], y[tr])
        rows.append(pd.DataFrame({"row": te, "fold": name, "y_log": y[te], "p_log": model.predict(X.iloc[te])}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["row", "fold", "y_log", "p_log"])


def evaluate(make_model, table: pd.DataFrame, schemes) -> tuple[dict, dict]:
    """Returns ({scheme: metrics incl. per-fold}, {scheme: out-of-fold frame})."""
    res, oof = {}, {}
    for s in schemes:
        o = out_of_fold(make_model, table, s)
        if o.empty:
            continue
        m = metrics(o["y_log"].to_numpy(), o["p_log"].to_numpy())
        m["per_fold"] = {f: metrics(g["y_log"].to_numpy(), g["p_log"].to_numpy()) for f, g in o.groupby("fold", sort=False)}
        res[s], oof[s] = m, o
    return res, oof


def selection_score(res: dict) -> float:
    """Geometric mean of the typical error factor over the 'new configuration' schemes. Lower is better."""
    vals = [res[s]["typical_error_factor"] for s in SELECTION_SCHEMES if s in res]
    return float(np.exp(np.mean(np.log(vals)))) if vals else float("inf")


def paired(oof_a: pd.DataFrame, oof_b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare two models on identical held-out configurations.

    Returns the mean difference in absolute log error (B minus A; negative = B better) with a
    bootstrap 95 % interval over configurations, and the share of configurations where B is closer."""
    a = oof_a.sort_values("row").reset_index(drop=True)
    b = oof_b.sort_values("row").reset_index(drop=True)
    if not (a["row"].to_numpy() == b["row"].to_numpy()).all():
        raise ValueError("The two models were not evaluated on the same configurations.")
    d = (np.abs(b["p_log"] - b["y_log"]) - np.abs(a["p_log"] - a["y_log"])).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"mean_diff_abs_log_error": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "b_closer_percent": float(100 * (d < -1e-9).mean()), "identical_percent": float(100 * (np.abs(d) <= 1e-9).mean()), "n": int(len(d))}
