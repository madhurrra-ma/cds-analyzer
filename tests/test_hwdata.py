"""The PARAM Ananta hardware-counter dataset: build, replacement, validation, loading and analysis."""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cds import analysis, hwdata, loader, service

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "cluster_hw" / "raw"
KEY = ["algorithm", "initial_size", "threads", "workload", "update_rate", "rep", "measurement_group"]
CFG = ["algorithm", "initial_size", "threads", "workload", "update_rate"]


@pytest.fixture(scope="module")
def built():
    return hwdata.build()


def test_final_counts(built):
    d, _ = built
    assert len(d) == 13608
    assert d.groupby("algorithm").size().to_dict() == {a: 2268 for a in
                                                       ["LL_COUPLING", "LL_HARRIS_OPT", "LL_LAZY", "LL_OPTIK", "LL_OPTIK_GL", "LL_PUGH"]}
    assert d[CFG + ["rep"]].drop_duplicates().shape[0] == 4536
    assert d[CFG].drop_duplicates().shape[0] == 1512
    assert not d.duplicated(KEY).any()


def test_old_coupling_records_are_replaced_not_appended(built):
    d, log = built
    c = d[d["algorithm"] == "LL_COUPLING"]
    assert set(c["job_id"]) == {7848} and set(c["source_kind"]) == {"replacement"}
    assert 7789 not in set(d["job_id"])
    r = log["replacements"][0]
    assert r["removed_records"] == 2268 and r["added_records"] == 2268 and r["removed_job_ids"] == [7789]
    assert (c["mops"] > 0).all()


def test_other_five_algorithms_are_unchanged(built):
    d, _ = built
    for a in ["LL_HARRIS_OPT", "LL_LAZY", "LL_OPTIK", "LL_OPTIK_GL", "LL_PUGH"]:
        raw = pd.read_csv(RAW / "original_upload" / f"benchmark_results_{a}.csv").sort_values(KEY).reset_index(drop=True)
        mine = d[d["algorithm"] == a][raw.columns].sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(raw, mine, check_dtype=False)


def test_raw_files_are_untouched():
    rec = RAW / "coupling_recovery_job7848" / "benchmark_results_LL_COUPLING.csv"
    assert hashlib.sha256(rec.read_bytes()).hexdigest().startswith("8e22e50fdc740d06")
    old = RAW / "original_upload" / "benchmark_results_LL_COUPLING.csv"
    assert hashlib.sha256(old.read_bytes()).hexdigest().startswith("f30d112097f0f481")


def test_all_validation_checks_pass(built):
    v = hwdata.validate(built[0], hwdata.manifest()["expected"])
    assert v["ok"], [k for k, x in v["checks"].items() if not x["passed"]]


def test_validation_catches_duplicates_and_missing_rows(built):
    d = built[0]
    bad = pd.concat([d, d.head(3)])
    v = hwdata.validate(bad)
    assert not v["checks"]["no duplicate measurement keys"]["passed"] and not v["checks"]["total records"]["passed"]
    v2 = hwdata.validate(d.iloc[1:])["checks"]
    assert not v2["every configuration has 3 groups x 3 repetitions"]["passed"] and not v2["complete parameter grid"]["passed"]


def test_processed_file_matches_a_fresh_build(built):
    on_disk = pd.read_csv(hwdata.MEASUREMENTS)
    assert len(on_disk) == 13608 and list(on_disk.columns[:20]) == hwdata.RAW_COLUMNS
    assert np.allclose(on_disk["mops"].to_numpy(), built[0]["mops"].to_numpy())


def test_loader_keeps_each_group_as_its_own_execution():
    df, rep = loader.load([("hw", hwdata.MEASUREMENTS)])
    assert rep["rows_used"] == 13608 and rep["duplicates"] == 0 and rep["min_reps"] == rep["max_reps"] == 9
    assert rep["measurement_groups"] == ["branch", "cache", "cpu"]
    cpu = df[df["measurement_group"] == "cpu"]
    assert cpu["cycles"].notna().all() and cpu["cache_misses"].isna().all() and cpu["branches"].isna().all()


def test_raw_grouped_csv_can_be_uploaded_directly():
    df, rep = loader.load([("c.csv", RAW / "coupling_recovery_job7848" / "benchmark_results_LL_COUPLING.csv")])
    assert rep["rows_used"] == 2268 and set(rep["counters"]) == {"cycles", "instructions", "cache_references", "cache_misses",
                                                                 "branches", "branch_misses"}


def test_counters_are_normalised_by_their_own_groups_throughput():
    df, _ = loader.load([("hw", hwdata.MEASUREMENTS)])
    agg = analysis.aggregate(df)
    r = agg.query("algorithm == 'LL_COUPLING' and initial_size == 1024 and threads == 32 and workload == 0 and update_rate == 100").iloc[0]
    g = df.query("algorithm == 'LL_COUPLING' and initial_size == 1024 and threads == 32 and workload == 0 and update_rate == 100")
    cache = g[g["measurement_group"] == "cache"]
    expected = cache["cache_misses"].mean() / (cache["mops"].mean() * 1e6 * 4)
    assert r["cache_misses_per_op"] == pytest.approx(expected)
    wrong = cache["cache_misses"].mean() / (g["mops"].mean() * 1e6 * 4)   # using all nine runs would differ
    assert abs(r["cache_misses_per_op"] / wrong - 1) > 0.01
    assert r["mops"] == pytest.approx(g["mops"].mean()) and r["reps"] == 9


def test_website_and_ml_table_use_identical_metrics():
    df, _ = loader.load([("hw", hwdata.MEASUREMENTS)])
    agg = analysis.aggregate(df)
    t = pd.read_csv(hwdata.ML_TABLE)
    m = agg.merge(t, on=CFG, suffixes=("", "_t"))
    assert len(m) == 1512
    for c in ["ipc", "cache_miss_rate", "branch_miss_rate", "cycles_per_op", "cache_misses_per_op", "branch_misses_per_op"]:
        assert np.allclose(m[c], m[c + "_t"], rtol=1e-9), c


def test_ml_table_has_hardware_context_and_no_cross_group_ratios():
    t = pd.read_csv(hwdata.ML_TABLE)
    assert {"hw_logical_cpus", "hw_numa_nodes", "hw_l2_kb_per_core", "node", "affinity_note", "list_fits_in_l2",
            "mops_cpu_runs", "mops_cache_runs", "mops_branch_runs"} <= set(t.columns)
    assert not any("per_instruction" in c for c in t.columns)
    assert (t["hw_logical_cpus"] == 128).all() and t["list_fits_in_l2"].all()


def test_recovered_coupling_runs_at_full_clock():
    t = pd.read_csv(hwdata.ML_TABLE)
    assert t.groupby("algorithm")["cycles_per_thread_ghz"].median().between(3.9, 4.3).all()


def test_hardware_description_from_lscpu():
    hw = hwdata.hardware()
    n = hw["nodes"]["node2"]
    assert n["model"] == "INTEL(R) XEON(R) GOLD 6548Y+" and n["physical_cores"] == 64 and n["numa_nodes"] == 2
    assert n["numa_cpus"] == {"node0": "0-31,64-95", "node1": "32-63,96-127"} and n["l3_kb_per_socket"] == 61440
    assert "NO_SET_CPU" in hw["runs"]["LL_COUPLING"]["affinity"]


def test_service_bundled_dataset():
    data = service.load_data("cluster_hw")
    assert data["report"]["rows_used"] == 13608 and len(data["overview"]["algorithms"]) == 6


def test_api_hardware_and_validation_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import api
    c = TestClient(api.app)
    v = c.get("/api/datasets/cluster_hw/validation").json()
    assert v["records"] == 13608 and v["validation"]["ok"] and v["build"]["replacements"][0]["added_job_ids"] == [7848]
    assert c.get("/api/hardware").json()["nodes"]["node1"]["logical_cpus"] == 128
    r = c.post("/api/explain", json={"data": "cluster_hw", "condition": {"initial_size": 1024, "workload": 0, "update_rate": 40},
                                     "dry_run": True}).json()
    assert any("Hardware counters for the same condition" in i["title"] for i in r["evidence"])
