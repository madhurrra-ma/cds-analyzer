"""Statistics on a clean benchmark table: per-configuration summary, speedup, counter ratios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import CONFIG, COUNTERS

COND = ["algorithm", "initial_size", "workload", "update_rate"]  # a configuration without threads


def aggregate(df: pd.DataFrame, duration_ms: float = 4000.0) -> pd.DataFrame:
    """One row per configuration: mean/SD/median throughput, speedup and derived counter metrics."""
    g = df.groupby(CONFIG)
    agg = g["mops"].agg(mops="mean", mops_sd="std", mops_median="median", reps="count").reset_index()
    agg["cv_percent"] = 100 * agg["mops_sd"] / agg["mops"]

    base = agg[agg["threads"] == 1][COND + ["mops"]].rename(columns={"mops": "mops_1thread"})
    agg = agg.merge(base, on=COND, how="left")
    agg["speedup"] = agg["mops"] / agg["mops_1thread"]
    agg["efficiency"] = agg["speedup"] / agg["threads"]

    present = [c for c in COUNTERS if c in df.columns and df[c].notna().any()]
    if present:
        agg = agg.merge(g[present].mean().reset_index(), on=CONFIG, how="left")
        if "duration_ms" in df.columns:
            dur = g["duration_ms"].mean().reset_index(name="_dur")
            agg = agg.merge(dur, on=CONFIG, how="left")
            agg["_dur"] = agg["_dur"].fillna(duration_ms)
        else:
            agg["_dur"] = duration_ms
        # Operations completed per run, per counter: the mean throughput of the runs in which that counter was measured.
        # With one execution per row measuring every counter this is simply the mean throughput. With grouped data
        # (cpu / cache / branch collected in separate executions) each counter is normalised by its own group's runs,
        # so no counter is divided by throughput from a different execution.
        ops_of = {}
        for c in present:
            m = df.loc[df[c].notna()].groupby(CONFIG)["mops"].mean().rename("_m").reset_index()
            mm = agg[CONFIG].merge(m, on=CONFIG, how="left")["_m"].to_numpy()
            ops_of[c] = mm * 1e6 * agg["_dur"].to_numpy() / 1000.0
        ops = agg["mops"] * 1e6 * agg["_dur"] / 1000.0
        if {"instructions", "cycles"} <= set(present):
            agg["ipc"] = agg["instructions"] / agg["cycles"]
        if {"cache_misses", "cache_references"} <= set(present):
            agg["cache_miss_rate"] = agg["cache_misses"] / agg["cache_references"]
        if "cache_misses" in present:
            agg["cache_misses_per_op"] = agg["cache_misses"] / ops_of["cache_misses"]
        if "cycles" in present:
            agg["cycles_per_op"] = agg["cycles"] / ops_of["cycles"]
        if "instructions" in present:
            agg["instructions_per_op"] = agg["instructions"] / ops_of["instructions"]
        if "cache_references" in present:
            agg["cache_references_per_op"] = agg["cache_references"] / ops_of["cache_references"]
        if "branches" in present:
            agg["branches_per_op"] = agg["branches"] / ops_of["branches"]
        if "context_switches" in present:
            agg["context_switches_per_s"] = agg["context_switches"] / (agg["_dur"] / 1000.0)
        if {"branch_misses", "branches"} <= set(present):
            agg["branch_miss_rate"] = agg["branch_misses"] / agg["branches"]
        if "branch_misses" in present:
            agg["branch_misses_per_op"] = agg["branch_misses"] / ops_of["branch_misses"]
        if "cpu_migrations" in present:
            agg["cpu_migrations_per_s"] = agg["cpu_migrations"] / (agg["_dur"] / 1000.0)
        if "page_faults" in present:
            agg["page_faults_per_s"] = agg["page_faults"] / (agg["_dur"] / 1000.0)
        if {"cycles", "ref_cycles"} <= set(present):
            agg["cpu_frequency_ratio"] = agg["cycles"] / agg["ref_cycles"]  # >1 turbo, <1 throttled or idle
        if {"l1d_load_misses", "l1d_loads"} <= set(present):
            agg["l1d_load_miss_rate"] = agg["l1d_load_misses"] / agg["l1d_loads"]
        if {"llc_load_misses", "llc_loads"} <= set(present):
            agg["llc_load_miss_rate"] = agg["llc_load_misses"] / agg["llc_loads"]
        if "mem_loads" in present:
            agg["mem_loads_per_op"] = agg["mem_loads"] / ops_of["mem_loads"]
        if "mem_stores" in present:
            agg["mem_stores_per_op"] = agg["mem_stores"] / ops_of["mem_stores"]
        td = [c for c in ("topdown_retiring", "topdown_bad_spec", "topdown_fe_bound", "topdown_be_bound") if c in present]
        if len(td) == 4:
            total = agg[td].sum(axis=1)
            for c in td:
                agg[c + "_share"] = agg[c] / total
        agg = agg.drop(columns="_dur")
    return agg


def best_algorithm(agg: pd.DataFrame) -> pd.DataFrame:
    """Fastest algorithm for every (size, workload, update rate, threads), with its lead over the runner-up."""
    keys = ["initial_size", "workload", "update_rate", "threads"]
    rows = []
    for k, grp in agg.groupby(keys):
        s = grp.sort_values("mops", ascending=False)
        lead = s["mops"].iloc[0] / s["mops"].iloc[1] - 1 if len(s) > 1 else np.nan
        rows.append({**dict(zip(keys, k)), "best_algorithm": s["algorithm"].iloc[0],
                     "mops": s["mops"].iloc[0], "lead_over_second_percent": 100 * lead})
    return pd.DataFrame(rows)


def overview(df: pd.DataFrame, agg: pd.DataFrame) -> dict:
    return {
        "algorithms": sorted(df["algorithm"].unique()),
        "sizes": sorted(int(v) for v in df["initial_size"].unique()),
        "threads": sorted(int(v) for v in df["threads"].unique()),
        "workloads": sorted(int(v) for v in df["workload"].unique()),
        "update_rates": sorted(int(v) for v in df["update_rate"].unique()),
        "median_cv_percent": float(agg["cv_percent"].median()) if agg["cv_percent"].notna().any() else float("nan"),
        "noisy_share_percent": float(100 * (agg["cv_percent"] > 10).mean()),
    }


def scaling_decomposition(agg: pd.DataFrame) -> pd.DataFrame:
    """Split the growth in CPU cycles per operation, relative to one thread, into two measured parts.

    cycles/op = (instructions/op) ÷ (instructions/cycle), so
    cycle growth = work growth × stall growth, where
      work growth  = instructions per operation at T threads ÷ at 1 thread (retries, spinning, waiting loops)
      stall growth = IPC at 1 thread ÷ IPC at T threads (cycles lost waiting, e.g. on memory)
    This is arithmetic on the counters, not a model. What causes each part is a separate question.
    """
    need = {"cycles_per_op", "instructions_per_op", "ipc"}
    if not need <= set(agg.columns):
        return pd.DataFrame()
    base = agg[agg["threads"] == 1][COND + ["cycles_per_op", "instructions_per_op", "ipc"]]
    base = base.rename(columns={"cycles_per_op": "c1", "instructions_per_op": "i1", "ipc": "ipc1"})
    d = agg[agg["threads"] > 1].merge(base, on=COND, how="inner")
    d["cycle_growth"] = d["cycles_per_op"] / d["c1"]
    d["work_growth"] = d["instructions_per_op"] / d["i1"]
    d["stall_growth"] = d["ipc1"] / d["ipc"]
    return d[COND + ["threads", "speedup", "cycle_growth", "work_growth", "stall_growth"]]
