"""Compare an uploaded run with the reference (cluster) dataset.

Raw throughput is not comparable across machines, so the comparison is on
speedup curves and on which algorithm ranks best, for configurations both have.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import CONFIG

KEYS = ["initial_size", "workload", "update_rate", "threads"]


def matched(user: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    cols = CONFIG + ["mops", "speedup", "efficiency"]
    m = user[cols].merge(ref[cols], on=CONFIG, suffixes=("_user", "_ref"))
    m["throughput_ratio"] = m["mops_user"] / m["mops_ref"]
    m["speedup_gap"] = m["speedup_user"] - m["speedup_ref"]
    return m


def _spearman(a: pd.Series, b: pd.Series) -> float:
    ra, rb = a.rank(), b.rank()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def ranking_agreement(m: pd.DataFrame) -> pd.DataFrame:
    """Per condition: do both machines rank the algorithms the same way?"""
    rows = []
    for k, grp in m.groupby(KEYS):
        if len(grp) < 3:
            continue
        rows.append({
            **dict(zip(KEYS, k)),
            "algorithms_compared": len(grp),
            "rank_correlation": _spearman(grp["mops_user"], grp["mops_ref"]),
            "best_user": grp.loc[grp["mops_user"].idxmax(), "algorithm"],
            "best_reference": grp.loc[grp["mops_ref"].idxmax(), "algorithm"],
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["same_best"] = out["best_user"] == out["best_reference"]
    return out


def summary(m: pd.DataFrame, rank: pd.DataFrame) -> dict:
    if m.empty:
        return {"matched_configurations": 0}
    multi = m[m["threads"] > 1]
    return {
        "matched_configurations": int(len(m)),
        "median_throughput_ratio": float(m["throughput_ratio"].median()),
        "median_speedup_gap": float(multi["speedup_gap"].median()) if len(multi) else float("nan"),
        "median_rank_correlation": float(rank["rank_correlation"].median()) if len(rank) else float("nan"),
        "same_best_share_percent": float(100 * rank["same_best"].mean()) if len(rank) else float("nan"),
        "conditions_ranked": int(len(rank)),
    }
