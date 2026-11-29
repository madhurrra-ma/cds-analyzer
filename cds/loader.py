"""Read benchmark CSV files into one standard table.

Accepts both layouts produced so far:
  cluster : algorithm,initial_size,range,threads,workload,update_rate,rep,duration_ms,mops,...
  laptop  : algorithm,threads,list_size,range,update_rate,workload,run,throughput_mops,cycles,...
"""
from __future__ import annotations

import pandas as pd

ALIASES = {
    "list_size": "initial_size",
    "size": "initial_size",
    "run": "rep",
    "repetition": "rep",
    "throughput_mops": "mops",
    "throughput": "mops",
    "nthreads": "threads",
    "update": "update_rate",
    "ref-cycles": "ref_cycles", "page-faults": "page_faults", "cache-references": "cache_references",
    "cache-misses": "cache_misses", "branch-misses": "branch_misses", "context-switches": "context_switches",
    "cpu-migrations": "cpu_migrations", "l1-dcache-loads": "l1d_loads", "l1-dcache-load-misses": "l1d_load_misses",
    "llc-loads": "llc_loads", "llc-load-misses": "llc_load_misses",
}
REQUIRED = ["algorithm", "threads", "initial_size", "workload", "update_rate", "mops"]
COUNTERS = [
    "cycles", "instructions", "cache_references", "cache_misses",
    "branches", "branch_misses", "context_switches", "cpu_migrations",
    # Extended PMU metrics: accepted and analysed when a collector provides them (perf stat or a
    # perf_event_open-based collector). Column names follow perf event names with '-' replaced by '_'.
    "ref_cycles", "page_faults", "l1d_loads", "l1d_load_misses", "llc_loads", "llc_load_misses",
    "mem_loads", "mem_stores",
    "topdown_retiring", "topdown_bad_spec", "topdown_fe_bound", "topdown_be_bound",
]
CONFIG = ["algorithm", "initial_size", "workload", "update_rate", "threads"]
WORKLOAD_NAMES = {0: "Uniform", 2: "Skewed"}


class BadCSV(ValueError):
    """The file is not a raw per-run benchmark table."""


GROUPED = ["measurement_group", "event_1", "event_2", "counter_1", "counter_2"]


def _unstack_groups(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Grouped hardware-counter format (one row per execution, two counters named in event_1/event_2) -> one counter
    column per event. Each row stays one execution: its counters and its own throughput stay together, and columns
    of events measured in other executions are left empty (never filled from another run)."""
    if not set(GROUPED) <= set(df.columns):
        return df
    df = df.copy()
    for ev_col, val_col in (("event_1", "counter_1"), ("event_2", "counter_2")):
        for ev in df[ev_col].dropna().unique():
            col = ALIASES.get(str(ev).strip().lower(), str(ev).strip().lower().replace("-", "_"))
            if col not in COUNTERS:
                raise BadCSV(f"{name}: unknown perf event '{ev}' in {ev_col}.")
            m = df[ev_col] == ev
            if col not in df.columns:
                df[col] = float("nan")
            df.loc[m, col] = pd.to_numeric(df.loc[m, val_col], errors="coerce")
    df["measurement_group"] = df["measurement_group"].astype(str).str.strip()
    return df.drop(columns=["event_1", "event_2", "counter_1", "counter_2"])


def normalize(df: pd.DataFrame, name: str = "file") -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df = df.rename(columns={c: ALIASES[c] for c in df.columns if c in ALIASES})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise BadCSV(
            f"{name}: missing column(s) {', '.join(missing)}. "
            "Upload the raw per-run CSV (one row per benchmark run), not a summary or pivot table."
        )
    df = _unstack_groups(df, name)
    if "rep" not in df.columns:
        df["rep"] = df.groupby(CONFIG + (["measurement_group"] if "measurement_group" in df.columns else [])).cumcount() + 1
    for c in ["threads", "initial_size", "workload", "update_rate", "mops", "rep", *COUNTERS]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["algorithm"] = df["algorithm"].astype(str).str.strip()
    return df


def load(files: list[tuple[str, object]]) -> tuple[pd.DataFrame, dict]:
    """files: (name, path-or-buffer) pairs. Returns the clean table and a validation report."""
    frames, skipped = [], []
    for name, src in files:
        try:
            frames.append(normalize(pd.read_csv(src), name).assign(source_file=name))
        except BadCSV as e:
            skipped.append(str(e))
        except Exception as e:  # unreadable file
            skipped.append(f"{name}: could not be read ({e})")
    if not frames:
        raise BadCSV("No usable CSV. " + " ".join(skipped))
    raw = pd.concat(frames, ignore_index=True)

    failed = pd.Series(False, index=raw.index)
    if "exit_code" in raw.columns:
        failed |= pd.to_numeric(raw["exit_code"], errors="coerce").fillna(1) != 0
    bad_value = raw[["threads", "initial_size", "workload", "update_rate", "mops"]].isna().any(axis=1) | (raw["mops"] <= 0)
    grouped = "measurement_group" in raw.columns
    if grouped:
        raw["measurement_group"] = raw["measurement_group"].fillna("all")
    dup = raw.duplicated(CONFIG + ["rep"] + (["measurement_group"] if grouped else []), keep="first")
    clean = raw[~(failed | bad_value | dup)].copy()
    for c in ["threads", "initial_size", "workload", "update_rate", "rep"]:
        clean[c] = clean[c].astype(int)

    reps = clean.groupby(CONFIG).size()
    report = {
        "files": len(frames),
        "skipped_files": skipped,
        "rows_read": len(raw),
        "rows_used": len(clean),
        "failed_runs": int(failed.sum()),
        "bad_values": int((bad_value & ~failed).sum()),
        "duplicates": int((dup & ~failed & ~bad_value).sum()),
        "configurations": int(len(reps)),
        "min_reps": int(reps.min()),
        "max_reps": int(reps.max()),
        "counters": [c for c in COUNTERS if c in clean.columns and (clean[c].fillna(0) != 0).any()],
        "empty_counters": [c for c in COUNTERS if c in clean.columns and not (clean[c].fillna(0) != 0).any()],
        "measurement_groups": sorted(clean["measurement_group"].unique().tolist()) if grouped else [],
    }
    clean = clean.drop(columns=report["empty_counters"])
    return clean, report
