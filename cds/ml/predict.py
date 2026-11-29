"""Load the saved model and predict throughput, with a conformal interval, its measured coverage and a note
on how far the query is from the training data."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import conformal, features, shapley

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "throughput_model.joblib"

STATUS_TEXT = {
    "grid": "Inside the training data: every input value was measured.",
    "interp": "Between measured values: the model is interpolating.",
    "extrap": "Outside the measured range: the model is extrapolating.",
    "far": "Far outside the measured range: treat the number as a rough indication only.",
    "unsupported": "Not predictable: this algorithm or workload is not in the training data.",
}
INPUT_NAME = {"size": "list size", "threads": "thread count", "update": "update rate"}


class ModelUnavailable(RuntimeError):
    pass


def _compatible(art: dict) -> bool:
    b = art["meta"].get("bands", {}).get("grid", {})
    return "coverage_percent" in b and "shap_global" in art


def load(path: Path | str = MODEL_PATH) -> dict:
    """Load a saved model. If it cannot be read or is from an older format, retrain from the bundled
    reference data instead of failing."""
    path = Path(path)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art = joblib.load(path)
        art["model"].predict(art["background"].head(2))  # proves the loaded object actually works
        if not _compatible(art):
            raise ValueError("saved model is from an older format")
        art["meta"]["loaded_from"] = str(path)
        if art["meta"].get("sklearn_version") != sklearn.__version__:
            art["meta"]["note"] = (f"Saved with scikit-learn {art['meta'].get('sklearn_version')}, "
                                   f"running {sklearn.__version__}; loaded and checked.")
        return art
    except Exception as first:
        from . import train as tr
        ref = tr.ROOT / "data" / "reference_cluster.csv"
        if not ref.exists():
            raise ModelUnavailable(f"Could not load {path.name} ({first}) and the reference data is missing.") from first
        table, _ = tr.table_from_files([ref])
        art, _ = tr.train(table, full=False, log=lambda *_: None)
        art["meta"]["loaded_from"] = "retrained from the reference data"
        art["meta"]["note"] = f"The saved model could not be used ({type(first).__name__}: {first}); a fresh one was trained."
        return art


def _where(value: float, seen: list) -> str:
    seen = sorted(seen)
    if any(abs(value - s) < 1e-9 for s in seen):
        return "grid"
    if seen[0] < value < seen[-1]:
        return "interp"
    return "extrap"


def choose_band(bands: dict, parts: dict) -> tuple[str, dict, bool]:
    """Pick the calibrated band for this kind of query. Returns (kind, band, calibrated)."""
    new = {k: v for k, v in parts.items() if v != "grid"}
    if not new:
        return "grid", bands["grid"], True
    if len(new) == 1:
        (k, v), = new.items()
        key = f"{k}_{v}"
        if key in bands:
            return key, bands[key], True
    if set(new) == {"threads", "update"} and "threads_update_joint" in bands:
        return "threads_update_joint", bands["threads_update_joint"], True
    # A combination no validation scheme reproduced: use the widest applicable band and say so.
    cands = [bands[f"{k}_{v}"] for k, v in new.items() if f"{k}_{v}" in bands] or [bands["grid"]]
    widest = {"lo": min(b["lo"] for b in cands), "hi": max(b["hi"] for b in cands),
              "coverage_percent": min(b.get("coverage_percent", np.nan) for b in cands), "coverage_testable": False}
    return "combination", widest, False


def predict(art: dict, configs: pd.DataFrame) -> pd.DataFrame:
    """Adds predicted throughput, a conformal interval and the training-data status to each row."""
    grid, bands = art["meta"]["grid"], art["meta"]["bands"]
    X = configs[features.INPUTS].reset_index(drop=True).copy()
    ok = X["algorithm"].isin(grid["algorithm"]) & X["workload"].isin(grid["workload"]) & (X["threads"] >= 1) & (X["initial_size"] >= 1)
    out = X.copy()
    p_log = np.full(len(X), np.nan)
    if ok.any():
        p_log[ok.to_numpy()] = art["model"].predict(X[ok])
    out["predicted_mops"] = np.exp(p_log)

    rows = []
    for i, r in X.iterrows():
        if not ok[i]:
            rows.append((np.nan, np.nan, "unsupported", "algorithm or workload not in the training data", "none", np.nan, False))
            continue
        parts = {"size": _where(r["initial_size"], grid["initial_size"]), "threads": _where(r["threads"], grid["threads"]),
                 "update": _where(r["update_rate"], grid["update_rate"])}
        kind, band, calibrated = choose_band(bands, parts)
        lo, hi = conformal.interval(p_log[i], band)
        notes = [f"{INPUT_NAME[k]} {'between measured values' if v == 'interp' else 'outside the measured range'}"
                 for k, v in parts.items() if v != "grid"]
        status = "extrap" if "extrap" in parts.values() else "interp" if "interp" in parts.values() else "grid"
        smin, smax, tmax = min(grid["initial_size"]), max(grid["initial_size"]), max(grid["threads"])
        if r["initial_size"] > 8 * smax or r["initial_size"] < smin / 8 or r["threads"] > 2 * tmax:
            status = "far"
            calibrated = False
            notes.append("beyond any distance tested during validation")
        rows.append((lo, hi, status, "; ".join(notes) or "all input values measured", kind,
                     band.get("coverage_percent", np.nan), calibrated))
    cols = ["low_mops", "high_mops", "status", "status_detail", "interval_kind", "interval_coverage_percent", "interval_calibrated"]
    for j, c in enumerate(cols):
        out[c] = [r[j] for r in rows]
    return out


def explain(art: dict, config: dict, detail: bool = False) -> dict:
    """SHAP values of the deployed model for one configuration, on its engineered features.

    Returns grouped exact values (and, with detail=True, sampled per-property values) as additive
    contributions to log throughput and as multiplicative factors on throughput."""
    phi, base = shapley.grouped(art["model"], config, art["background"])
    out = {"baseline_mops": float(np.exp(base)), "log_contributions": phi,
           "factors": {k: float(np.exp(v)) for k, v in phi.items()},
           "predicted_mops": float(np.exp(base + sum(phi.values())))}
    if detail:
        per = shapley.per_feature(art["model"], config, art["background"])
        out["per_feature"] = {k: {"factor": float(np.exp(m)), "log": m, "se_log": se} for k, (m, se) in per.items()}
    return out


def measured(art: dict, config: dict) -> float | None:
    """The measured value for this exact configuration, if it is in the training data."""
    t = art["train_table"]
    m = np.ones(len(t), bool)
    for k in features.INPUTS:
        m &= (t[k] == config[k]).to_numpy()
    return float(t.loc[m, "mops"].iloc[0]) if m.any() else None


def speedup_table(art: dict, sel: pd.DataFrame) -> pd.DataFrame:
    """Measured speedup of an upload next to the model's predicted speedup for the same configurations.

    Speedup is used because absolute throughput differs between machines."""
    q = sel[features.INPUTS + ["mops", "speedup"]].reset_index(drop=True)
    p = predict(art, q)
    one = predict(art, q.assign(threads=1))
    out = q.rename(columns={"mops": "measured_mops", "speedup": "measured_speedup"})
    out["predicted_speedup"] = (p["predicted_mops"] / one["predicted_mops"]).to_numpy()
    out["status"] = p["status"].to_numpy()
    out = out[out["status"] != "unsupported"]
    out["speedup_ratio"] = out["measured_speedup"] / out["predicted_speedup"]
    return out[["algorithm", "threads", "measured_mops", "measured_speedup", "predicted_speedup", "speedup_ratio", "status"]]
