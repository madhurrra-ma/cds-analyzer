"""Build the final PARAM Ananta hardware-counter dataset from the raw files, validate it, and describe the hardware.

    python -m cds.hwdata          # rebuild data/processed/*, print the validation report

Data model
----------
Raw files are in the original long format: one row per (configuration, repetition, measurement group). The three
groups (cpu: cycles + instructions, cache: cache-references + cache-misses, branch: branches + branch-misses) were
collected in **separate executions**, so each row keeps its own throughput (`mops`). Nothing here combines counters
from different groups into one row.

Replacement
-----------
`data/cluster_hw/manifest.json` lists the base files and the replacements. For each replacement, every base row of
that algorithm is removed and the replacement file's rows are added. Raw files are never modified.

Outputs (data/processed/)
-------------------------
cluster_hw_measurements.csv  13,608 rows, original schema + provenance columns (the canonical final dataset)
cluster_hw_hardware.json     machine description parsed from lscpu, per node, plus per-algorithm run metadata
cluster_hw_ml_table.csv      one row per configuration: inputs, hardware context, throughput and counter metrics
                             with mean and SD per group (prepared for a later hardware-aware model; no model here)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HW_DIR = ROOT / "data" / "cluster_hw"
OUT_DIR = ROOT / "data" / "processed"
MEASUREMENTS = OUT_DIR / "cluster_hw_measurements.csv"
HARDWARE = OUT_DIR / "cluster_hw_hardware.json"
ML_TABLE = OUT_DIR / "cluster_hw_ml_table.csv"

CONFIG = ["algorithm", "initial_size", "threads", "workload", "update_rate"]
GROUPS = {"cpu": ("cycles", "instructions"), "cache": ("cache-references", "cache-misses"), "branch": ("branches", "branch-misses")}
RAW_COLUMNS = ["algorithm", "initial_size", "range", "threads", "workload", "update_rate", "rep", "measurement_group",
               "event_1", "event_2", "duration_ms", "mops", "job_id", "node", "exit_code", "counter_1", "counter_2",
               "perf_min_running_percent", "log_file", "perf_file"]


class DatasetError(ValueError):
    pass


def manifest(hw_dir: Path = HW_DIR) -> dict:
    return json.loads((hw_dir / "manifest.json").read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _read(path: Path, kind: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS if c not in d.columns]
    if missing:
        raise DatasetError(f"{path.name}: missing column(s) {', '.join(missing)}")
    return d.assign(source_file=str(path.relative_to(path.parents[2])), source_kind=kind, source_sha256=_sha(path))


def build(hw_dir: Path = HW_DIR) -> tuple[pd.DataFrame, dict]:
    """Final dataset (original schema + provenance) and a log of what was replaced."""
    m = manifest(hw_dir)
    base = pd.concat([_read(hw_dir / f, "original") for f in m["base"]], ignore_index=True)
    log = {"base_records": int(len(base)), "replacements": []}
    out = base
    for r in m["replacements"]:
        new = _read(hw_dir / r["file"], "replacement")
        if set(new["algorithm"]) != {r["algorithm"]}:
            raise DatasetError(f"{r['file']} contains algorithms other than {r['algorithm']}")
        removed = int((out["algorithm"] == r["algorithm"]).sum())
        removed_jobs = sorted(int(j) for j in out.loc[out["algorithm"] == r["algorithm"], "job_id"].unique())
        out = pd.concat([out[out["algorithm"] != r["algorithm"]], new], ignore_index=True)
        log["replacements"].append({"algorithm": r["algorithm"], "removed_records": removed, "removed_job_ids": removed_jobs,
                                    "added_records": int(len(new)), "added_job_ids": sorted(int(j) for j in new["job_id"].unique()),
                                    "file": r["file"], "build_flags": r.get("build_flags", "")})
    out = out.sort_values(m["measurement_key"]).reset_index(drop=True)
    return out, log


def validate(d: pd.DataFrame, expected: dict | None = None) -> dict:
    """Checks every rule the dataset must satisfy. Returns a report; `ok` is False if any check fails."""
    key = ["algorithm", "initial_size", "threads", "workload", "update_rate", "rep", "measurement_group"]
    checks = {}

    def check(name, passed, detail=""):
        checks[name] = {"passed": bool(passed), "detail": detail}

    exp = expected or {}
    per_algo = d.groupby("algorithm").size().to_dict()
    check("all six algorithms present", d["algorithm"].nunique() == exp.get("algorithms", 6), sorted(per_algo))
    check("records per algorithm", all(v == exp.get("records_per_algorithm", 2268) for v in per_algo.values()), per_algo)
    check("total records", len(d) == exp.get("records", 13608), int(len(d)))
    check("unique algorithm/configuration/repetition", d[CONFIG + ["rep"]].drop_duplicates().shape[0] == exp.get("algorithm_config_rep", 4536),
          int(d[CONFIG + ["rep"]].drop_duplicates().shape[0]))
    check("configurations", d[CONFIG].drop_duplicates().shape[0] == exp.get("configurations", 1512), int(d[CONFIG].drop_duplicates().shape[0]))
    check("no duplicate measurement keys", not d.duplicated(key).any(), int(d.duplicated(key).sum()))
    check("every configuration has 3 groups x 3 repetitions", (d.groupby(CONFIG).size() == 9).all())
    ok_events = all(((d["measurement_group"] == g) <= ((d["event_1"] == a) & (d["event_2"] == b))).all() for g, (a, b) in GROUPS.items())
    check("events match their measurement group", ok_events and set(d["measurement_group"]) == set(GROUPS))
    check("exit codes all 0", (d["exit_code"] == 0).all(), int((d["exit_code"] != 0).sum()))
    check("no missing values in measured columns", not d[["mops", "counter_1", "counter_2"]].isna().any().any())
    check("throughput > 0", (d["mops"] > 0).all(), int((d["mops"] <= 0).sum()))
    check("counters > 0", ((d["counter_1"] > 0) & (d["counter_2"] > 0)).all())
    sub = d[d["measurement_group"] != "cpu"]
    check("misses <= references / branches", (sub["counter_2"] <= sub["counter_1"]).all())
    check("no counter multiplexing", (d["perf_min_running_percent"] >= 100).all(), float(d["perf_min_running_percent"].min()))
    check("range = 2 x initial size", (d["range"] == 2 * d["initial_size"]).all())
    grid = {c: sorted(d[c].unique().tolist()) for c in ["initial_size", "threads", "workload", "update_rate", "rep"]}
    full = np.prod([len(v) for v in grid.values()]) * d["algorithm"].nunique() * len(GROUPS)
    check("complete parameter grid", full == len(d), grid)
    return {"ok": all(c["passed"] for c in checks.values()), "checks": checks}


# ----------------------------------------------------------------------------- hardware description
def parse_lscpu_file(path: Path) -> dict:
    info = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            info[k] = v

    def kb(s):
        m = re.match(r"([\d.]+)\s*([KMG])", s or "")
        return int(float(m.group(1)) * {"K": 1, "M": 1024, "G": 1024 ** 2}[m.group(2)]) if m else None

    def num(k):
        m = re.match(r"\d+", info.get(k, ""))
        return int(m.group()) if m else None

    numa = {k.replace(" CPU(s)", "").replace("NUMA ", ""): v for k, v in info.items() if k.startswith("NUMA node") and "CPU(s)" in k}
    return {
        "model": info.get("Model name"), "vendor": info.get("Vendor ID"), "architecture": info.get("Architecture"),
        "cpu_family": num("CPU family"), "cpu_model": num("Model"),
        "logical_cpus": num("CPU(s)"), "threads_per_core": num("Thread(s) per core"), "cores_per_socket": num("Core(s) per socket"),
        "sockets": num("Socket(s)"), "physical_cores": (num("Core(s) per socket") or 0) * (num("Socket(s)") or 0) or None,
        "numa_nodes": num("NUMA node(s)"), "numa_cpus": numa,
        "l1d_kb_per_core": kb(info.get("L1d cache")), "l1i_kb_per_core": kb(info.get("L1i cache")),
        "l2_kb_per_core": kb(info.get("L2 cache")), "l3_kb_per_socket": kb(info.get("L3 cache")),
        "reported_max_mhz": float(info["CPU max MHz"]) if info.get("CPU max MHz") else None,
        "flags_of_interest": [f for f in ("avx512f", "amx_tile", "tsx", "rtm", "waitpkg", "cat_l3", "mba") if f in info.get("Flags", "").split()],
        "source": str(path.relative_to(path.parents[3])),
    }


def hardware(hw_dir: Path = HW_DIR) -> dict:
    m = manifest(hw_dir)
    nodes = {n: parse_lscpu_file(hw_dir / f) for n, f in m["lscpu"].items()}
    return {"cluster": "PARAM Ananta, IIT Gandhinagar", "nodes": nodes, "runs": m["runs"],
            "notes": ["cache-references / cache-misses are last-level-cache events on this processor.",
                      "Observed core clock under load is about 4.1 GHz (cycles per thread per second); lscpu reports 2501 MHz, "
                      "which is the base frequency, not the turbo frequency.",
                      "Each measurement group was collected in a separate execution of the benchmark."]}


# ----------------------------------------------------------------------------- ML-ready table
def ml_table(d: pd.DataFrame, hw: dict) -> pd.DataFrame:
    """One row per configuration. Within each measurement group: mean counters over the three repetitions, divided by
    the mean throughput of the same group's runs (the same estimator the website uses), plus the per-run standard
    deviation of each metric as its spread. No ratio mixes counters or throughput from different executions."""
    x = d.copy()
    x["ops"] = x["mops"] * 1e6 * x["duration_ms"] / 1000.0
    rows = []
    for (g, (a, b)) in GROUPS.items():
        s = x[x["measurement_group"] == g].copy()
        a_, b_ = a.replace("-", "_"), b.replace("-", "_")
        ratio = {"cpu": "ipc", "cache": "cache_miss_rate", "branch": "branch_miss_rate"}[g]
        s[a_], s[b_] = s["counter_1"], s["counter_2"]
        s[f"{a_}_per_op"], s[f"{b_}_per_op"], s[ratio] = s[a_] / s["ops"], s[b_] / s["ops"], s[b_] / s[a_]
        grp = s.groupby(CONFIG)
        mean = grp[[a_, b_, "ops", "mops"]].mean()
        out = pd.DataFrame(index=mean.index)
        out[a_], out[b_] = mean[a_], mean[b_]
        out[f"{a_}_per_op"], out[f"{b_}_per_op"] = mean[a_] / mean["ops"], mean[b_] / mean["ops"]
        out[ratio] = mean[b_] / mean[a_]
        out[f"mops_{g}_runs"] = mean["mops"]
        sd = grp[[a_, b_, f"{a_}_per_op", f"{b_}_per_op", ratio, "mops"]].std()
        sd.columns = [f"{c}_sd" if c != "mops" else f"mops_{g}_runs_sd" for c in sd.columns]
        rows.append(out.join(sd))
    t = pd.concat(rows, axis=1).reset_index()
    allm = x.groupby(CONFIG)["mops"].agg(mops_all_runs="mean", mops_all_runs_sd="std", runs="count").reset_index()
    t = t.merge(allm, on=CONFIG)
    t["mops_cv_percent"] = 100 * t["mops_all_runs_sd"] / t["mops_all_runs"]
    one = t[t["threads"] == 1][["algorithm", "initial_size", "workload", "update_rate", "mops_all_runs"]].rename(columns={"mops_all_runs": "_m1"})
    t = t.merge(one, on=["algorithm", "initial_size", "workload", "update_rate"], how="left")
    t["speedup"] = t["mops_all_runs"] / t["_m1"]
    t = t.drop(columns="_m1")
    t["cycles_per_thread_ghz"] = t["cycles"] / (t["threads"] * 4.0) / 1e9  # cycles per thread per second over the 4 s run
    # hardware context (constant on this cluster today; columns exist so data from other machines can be added)
    run = {a: v for a, v in hw["runs"].items()}
    t["node"] = t["algorithm"].map(lambda a: run.get(a, {}).get("node"))
    t["job_id"] = t["algorithm"].map(lambda a: run.get(a, {}).get("job_id"))
    t["affinity_note"] = t["algorithm"].map(lambda a: run.get(a, {}).get("affinity"))
    for k in ("model", "logical_cpus", "physical_cores", "sockets", "numa_nodes", "threads_per_core",
              "l1d_kb_per_core", "l2_kb_per_core", "l3_kb_per_socket"):
        t[f"hw_{k}"] = t["node"].map(lambda n: hw["nodes"].get(n, {}).get(k))
    t["oversubscribed"] = t["threads"] > t["hw_logical_cpus"]
    t["exceeds_one_socket_cores"] = t["threads"] > t["hw_physical_cores"] / t["hw_sockets"]
    t["list_bytes_est"] = t["initial_size"] * 64          # one 64-byte cache line per node (ALIGNED nodes in ASCYLIB)
    t["list_fits_in_l2"] = t["list_bytes_est"] <= t["hw_l2_kb_per_core"] * 1024
    return t


def write(hw_dir: Path = HW_DIR, out_dir: Path = OUT_DIR) -> dict:
    d, log = build(hw_dir)
    rep = validate(d, manifest(hw_dir)["expected"])
    if not rep["ok"]:
        failed = [k for k, v in rep["checks"].items() if not v["passed"]]
        raise DatasetError("Validation failed: " + ", ".join(failed))
    hw = hardware(hw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir / MEASUREMENTS.name, index=False)
    (out_dir / HARDWARE.name).write_text(json.dumps(hw, indent=1), encoding="utf-8")
    ml_table(d, hw).to_csv(out_dir / ML_TABLE.name, index=False)
    return {"log": log, "validation": rep, "records": int(len(d))}


def main() -> None:
    r = write()
    print(json.dumps(r["log"], indent=1))
    for k, v in r["validation"]["checks"].items():
        print(f"[{'ok' if v['passed'] else 'FAIL'}] {k}" + (f": {v['detail']}" if v["detail"] != "" else ""))
    print(f"wrote {MEASUREMENTS.relative_to(ROOT)}, {HARDWARE.relative_to(ROOT)}, {ML_TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
