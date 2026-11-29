from pathlib import Path

import pandas as pd
import pytest

from cds import analysis, catalog, compare, loader, rules, scriptgen

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def ref():
    df, rep = loader.load([("ref", DATA / "reference_cluster.csv")])
    return df, rep, analysis.aggregate(df)


@pytest.fixture(scope="module")
def lap():
    df, rep = loader.load([("lap", DATA / "sample_laptop_perf.csv")])
    return df, rep, analysis.aggregate(df)


def test_reference_loads_completely(ref):
    df, rep, agg = ref
    assert rep["rows_used"] == 4536 and rep["configurations"] == 1512 and rep["min_reps"] == 3
    assert len(agg) == 1512 and rep["counters"] == []


def test_known_values(ref):
    _, _, agg = ref
    r = agg.query("algorithm=='LL_LAZY' and initial_size==8192 and workload==0 and update_rate==10 and threads==32").iloc[0]
    assert r["mops"] == pytest.approx(0.975, abs=1e-3)
    assert r["speedup"] == pytest.approx(19.62, abs=0.01)
    assert agg["cv_percent"].median() == pytest.approx(2.22, abs=0.01)


def test_laptop_columns_are_mapped(lap):
    df, rep, agg = lap
    assert rep["rows_used"] == 1260 and "cache_misses" in rep["counters"]
    assert {"ipc", "cache_misses_per_op", "cycles_per_op"} <= set(agg.columns)
    assert (agg["ipc"] > 0).all()


def test_pivot_table_is_rejected():
    pivot = pd.DataFrame({"threads": [1, 2], "LL_LAZY": [1.0, 2.0]})
    with pytest.raises(loader.BadCSV):
        loader.normalize(pivot, "pivot.csv")


def test_failed_and_bad_rows_dropped():
    df = pd.DataFrame({"algorithm": ["A"] * 4, "threads": [1, 1, 2, 2], "initial_size": 64, "workload": 0,
                       "update_rate": 10, "rep": [1, 2, 1, 2], "mops": [1.0, None, 2.0, 2.1], "exit_code": [0, 0, 1, 0]})
    path = DATA / "_tmp_bad.csv"
    df.to_csv(path, index=False)
    try:
        clean, rep = loader.load([("bad", path)])
    finally:
        path.unlink()
    assert len(clean) == 2 and rep["failed_runs"] == 1 and rep["bad_values"] == 1


def test_compare_and_rules(ref, lap):
    m = compare.matched(lap[2], ref[2])
    rank = compare.ranking_agreement(m)
    s = compare.summary(m, rank)
    assert s["matched_configurations"] > 0 and -1 <= s["median_rank_correlation"] <= 1
    f = rules.findings(ref[2])
    titles = {(x["algorithm"], x["title"]) for x in f}
    assert ("LL_COUPLING", "Does not scale with threads") in titles
    assert ("LL_OPTIK_GL", "Throughput collapses as updates increase") in titles
    assert len(rules.recommendations(ref[2])) == 36


def test_lscpu_parsing():
    text = """Architecture:            x86_64
CPU(s):                  16
Model name:              AMD Ryzen 7 5700U with Radeon Graphics
Thread(s) per core:      2
Core(s) per socket:      8
Socket(s):               1
L2 cache:                4 MiB (8 instances)
NUMA node(s):            1
"""
    info = catalog.parse_lscpu(text)
    assert info["_logical_cpus"] == 16 and info["_physical_cores"] == 8
    assert info["Model name"].startswith("AMD Ryzen 7 5700U") and info["L2 cache"].startswith("4 MiB")
    assert catalog.parse_lscpu("nothing useful")["_logical_cpus"] is None


def test_every_reference_algorithm_has_properties(ref):
    assert set(ref[0]["algorithm"].unique()) <= set(catalog.ALGORITHMS)


def test_generated_script_header_matches_loader():
    for perf in (True, False):
        script = scriptgen.generate(["LL_LAZY"], [64], [1, 2], [0], [10], use_perf=perf)
        header = next(line for line in script.splitlines() if line.startswith('echo "algorithm,'))
        cols = header.split('"')[1].split(",")
        assert set(loader.REQUIRED) <= set(cols)
        assert ("cache_misses" in cols) == perf
