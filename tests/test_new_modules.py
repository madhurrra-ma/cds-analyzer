"""Tests for the algorithm-property table, conformal intervals, perf parsing, hardware metrics and the REST API."""
import base64
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cds import algo_properties as ap
from cds import analysis, catalog, loader, perfparse, scriptgen
from cds.ml import conformal

ROOT = Path(__file__).parent.parent
FIX = Path(__file__).parent / "fixtures"
# Path to an ASCYLIB-Cpp checkout; the source-line test is skipped when it is not set or not found.
ASCYLIB = Path(os.environ.get("ASCYLIB_DIR", ROOT.parent / "ASCYLIB-Cpp"))


# ---------------------------------------------------------------- algorithm properties
def test_every_algorithm_has_complete_verified_entry():
    assert set(ap.ALGORITHMS) == {"LL_LAZY", "LL_COUPLING", "LL_HARRIS_OPT", "LL_OPTIK_GL", "LL_OPTIK", "LL_PUGH"}
    for a, p in ap.P.items():
        assert set(p["features"]) == set(ap.FEATURES), a
        assert p["evidence"] and all(ln.replace("-", "").isdigit() for _, ln in p["evidence"]), a
        assert p["file"].startswith("src/algorithms/linkedlist_")


def test_property_vectors_identify_each_algorithm():
    vecs = {tuple(ap.P[a]["features"].values()) for a in ap.ALGORITHMS}
    assert len(vecs) == len(ap.ALGORITHMS)


def test_key_properties_match_the_source_reading():
    f = {a: ap.P[a]["features"] for a in ap.ALGORITHMS}
    assert [a for a in ap.ALGORITHMS if f[a]["lock_free"]] == ["LL_HARRIS_OPT"]
    assert [a for a in ap.ALGORITHMS if f[a]["search_locks"]] == ["LL_COUPLING"]
    assert [a for a in ap.ALGORITHMS if f[a]["global_sync"]] == ["LL_OPTIK_GL"]
    assert [a for a in ap.ALGORITHMS if not f[a]["deferred_reclamation"]] == ["LL_COUPLING"]
    assert sorted(a for a in ap.ALGORITHMS if f[a]["version_validation"]) == ["LL_OPTIK", "LL_OPTIK_GL"]


@pytest.mark.skipif(not ASCYLIB.exists(), reason="ASCYLIB-Cpp checkout not available")
def test_cited_line_ranges_exist_in_the_source():
    for a, p in ap.P.items():
        lines = (ASCYLIB / p["file"]).read_text().splitlines()
        for _, ln in p["evidence"]:
            lo, hi = (int(x) for x in ln.split("-")) if "-" in ln else (int(ln), int(ln))
            assert 1 <= lo <= hi <= len(lines), (a, ln)


def test_property_document_is_generated():
    md = ap.markdown()
    assert "| Algorithm | Synchronization mechanism | CAS usage |" in md and "Makefile:23" in md


# ---------------------------------------------------------------- conformal
def test_conformal_quantiles_use_finite_sample_correction():
    r = np.arange(1, 20, dtype=float)  # n = 19: ceil(20 * 0.95) = 19 -> max, floor(20 * 0.05) = 1 -> min
    assert conformal.quantiles(r) == (1.0, 19.0)
    assert conformal.quantiles(np.array([0.1, 0.2])) == (-np.inf, np.inf)


def test_conformal_coverage_is_close_to_nominal_on_exchangeable_data():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(size=4000))
    g = pd.Series(np.repeat(np.arange(8), 500))
    cov = conformal.logo_coverage(r, g)
    assert cov["testable"] and 88 <= cov["coverage_percent"] <= 92


# ---------------------------------------------------------------- perf parsing
def test_perf_report_is_parsed_and_categorised():
    d = perfparse.parse_report((FIX / "perf_report_sample.txt").read_text())
    assert len(d) == 8 and d["overhead_percent"].iloc[0] == pytest.approx(41.27)
    cats = dict(zip(d["symbol"], d["category"]))
    assert cats["tas_lock"] == "lock / spin wait" and cats["_int_malloc"] == "memory allocation"
    assert d.loc[d["symbol"] == "native_queued_spin_lock_slowpath", "kind"].iloc[0] == "kernel"


def test_perf_stat_human_and_csv_formats():
    h = perfparse.parse_stat((FIX / "perf_stat_sample.txt").read_text()).set_index("event")["value"]
    assert h["cycles"] == 5_166_617_297 and "context-switches" not in h.index
    c = perfparse.parse_stat("5166617297,,cycles:u,4000,100.00,,\n42882582,,branch-misses:u,4000,100.00,4.56,of all branches")
    assert list(c["event"]) == ["cycles", "branch-misses"]
    assert perfparse.detect("nothing here") == "unknown"


# ---------------------------------------------------------------- hardware metrics
def test_extended_counters_are_derived(tmp_path):
    rows = []
    for t in (1, 2, 4):
        for rep in (1, 2):
            rows.append(dict(algorithm="LL_LAZY", initial_size=1024, threads=t, workload=0, update_rate=10, rep=rep, mops=1.0 * t,
                             cycles=4e9 * t, instructions=2e9 * t, ref_cycles=3.2e9 * t, branches=1e9, branch_misses=2e7,
                             page_faults=100, llc_loads=1e6, llc_load_misses=2e5,
                             topdown_retiring=4, topdown_bad_spec=1, topdown_fe_bound=2, topdown_be_bound=3))
    p = tmp_path / "x.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    df, rep = loader.load([("x", p)])
    agg = analysis.aggregate(df)
    r = agg.iloc[0]
    assert r["cpu_frequency_ratio"] == pytest.approx(1.25) and r["branch_miss_rate"] == pytest.approx(0.02)
    assert r["llc_load_miss_rate"] == pytest.approx(0.2) and r["topdown_be_bound_share"] == pytest.approx(0.3)
    status = catalog.metric_status(rep).set_index("Metric")
    assert status.loc["ref-cycles", "In this upload"] == "yes" and status.loc["memory loads / stores", "In this upload"] == "no"


def test_extended_collection_script_columns_are_understood_by_the_loader():
    sc = scriptgen.generate(["LL_LAZY"], [64], [1, 2], [0], [10], extended=True)
    header = next(l for l in sc.splitlines() if l.startswith('echo "algorithm,')).split('"')[1].split(",")
    assert "ref_cycles" in header and "llc_load_misses" in header
    assert all(c in loader.COUNTERS for c in header[10:])


# ---------------------------------------------------------------- REST API
@pytest.fixture(scope="module")
def client():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import api
    return TestClient(api.app)


def test_api_health_never_returns_the_key(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-value-123456")
    r = client.get("/api/health").json()
    assert r["llm_configured"] is True and "secret" not in str(r)


def test_api_predict_and_validation_errors(client):
    r = client.post("/api/predict", json=dict(algorithm="LL_LAZY", initial_size=2048, threads=16, workload=0, update_rate=10))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "interp" and body["low_mops"] < body["predicted_mops"] < body["high_mops"] and "shap" in body
    assert client.post("/api/predict", json=dict(algorithm="LL_NEW", initial_size=64, threads=1, update_rate=0)).status_code == 422
    assert client.post("/api/predict", json=dict(algorithm="LL_LAZY", initial_size=64, threads=1, update_rate=150)).status_code == 422


def test_api_explain_dry_run_and_missing_key(client, monkeypatch, tmp_path):
    req = {"data": "sample", "condition": {"initial_size": 1024, "workload": 0, "update_rate": 40}, "focus": ["LL_LAZY", "LL_COUPLING"],
           "prediction": dict(algorithm="LL_LAZY", initial_size=1024, threads=8, workload=0, update_rate=40), "dry_run": True}
    r = client.post("/api/explain", json=req).json()
    kinds = {i["kind"] for i in r["evidence"]}
    assert {"MEASURED", "PREDICTED", "SOURCE-FACT", "RULE"} <= kinds
    assert any("Algorithm comparison requested" in i["title"] for i in r["evidence"])
    from cds.llm import config
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)   # never read the developer's real .env
    assert client.post("/api/explain", json={**req, "dry_run": False}).status_code == 503
    csv = base64.b64encode((ROOT / "data" / "sample_laptop_perf.csv").read_bytes()).decode()
    up = client.post("/api/explain", json={**req, "csv_files": [{"name": "mine.csv", "content_base64": csv}]})
    assert up.status_code == 200
    bad = client.post("/api/explain", json={**req, "csv_files": [{"name": "bad.csv", "content_base64": base64.b64encode(b"a,b\n1,2").decode()}]})
    assert bad.status_code == 422 and "missing column" in bad.json()["detail"]
