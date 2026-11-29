from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cds import analysis, loader
from cds.ml import evaluate, features, models, predict, shapley, train

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def table():
    df, _ = loader.load([("ref", DATA / "reference_cluster.csv")])
    return features.config_table(analysis.aggregate(df))


@pytest.fixture(scope="module")
def art():
    return predict.load()


def test_one_row_per_configuration(table):
    assert len(table) == 1512 and not table.duplicated(features.INPUTS).any()


def test_group_folds_do_not_leak(table):
    for scheme, col in evaluate.GROUP_SCHEMES.items():
        for name, tr, te in evaluate.folds(table, scheme):
            assert set(table[col].iloc[tr]).isdisjoint(set(table[col].iloc[te]))
            assert len(tr) + len(te) == len(table)


def test_metrics_are_symmetric_in_ratio():
    y = np.log(np.array([1.0, 1.0]))
    assert evaluate.metrics(y, np.log([2.0, 2.0]))["typical_error_factor"] == pytest.approx(2.0)
    assert evaluate.metrics(y, np.log([0.5, 0.5]))["typical_error_factor"] == pytest.approx(2.0)


def test_log_linear_extrapolates_where_trees_cannot(table):
    """The reason for the model choice: hold out the largest list size."""
    X, y = table[features.INPUTS], np.log(table["mops"].to_numpy())
    te = (table["initial_size"] == 8192).to_numpy()
    err = {}
    for name in ("Random forest, log features and target", "Ridge only (log-linear with interactions)"):
        m = models.CANDIDATES[name]().fit(X[~te], y[~te])
        err[name] = evaluate.metrics(y[te], m.predict(X[te]))["typical_error_factor"]
    assert err["Ridge only (log-linear with interactions)"] < 2.5 < err["Random forest, log features and target"]


def test_saved_model_loads_and_predicts(art):
    q = pd.DataFrame([dict(algorithm="LL_LAZY", initial_size=1024, threads=16, workload=0, update_rate=10)])
    r = predict.predict(art, q).iloc[0]
    assert r["status"] == "grid" and r["low_mops"] < r["predicted_mops"] < r["high_mops"]
    measured = predict.measured(art, q.iloc[0].to_dict())
    assert measured is not None and 0.6 < r["predicted_mops"] / measured < 1.6


def test_status_reflects_distance_from_training_data(art):
    base = dict(algorithm="LL_OPTIK", initial_size=1024, threads=8, workload=0, update_rate=10)
    q = pd.DataFrame([base, {**base, "initial_size": 2048}, {**base, "initial_size": 32768},
                      {**base, "initial_size": 10_000_000}, {**base, "algorithm": "LL_UNKNOWN"}, {**base, "threads": 12}])
    r = predict.predict(art, q)
    assert list(r["status"]) == ["grid", "interp", "extrap", "far", "unsupported", "interp"]
    assert np.isnan(r["predicted_mops"].iloc[4])
    width = np.log(r["high_mops"] / r["low_mops"])
    assert width.iloc[2] > width.iloc[0]  # extrapolation gets a wider band than a measured configuration


def test_bigger_list_is_predicted_slower(art):
    base = dict(algorithm="LL_PUGH", threads=8, workload=0, update_rate=40)
    p = predict.predict(art, pd.DataFrame([{**base, "initial_size": s} for s in (64, 512, 4096, 32768)]))["predicted_mops"]
    assert p.is_monotonic_decreasing


def test_shapley_adds_up_to_the_prediction(art):
    c = dict(algorithm="LL_OPTIK_GL", initial_size=2048, threads=24, workload=2, update_rate=80)
    e = predict.explain(art, c)
    direct = float(predict.predict(art, pd.DataFrame([c]))["predicted_mops"].iloc[0])
    assert e["predicted_mops"] == pytest.approx(direct, rel=1e-6)
    assert {"list size", "threads", "update rate", "workload", "algorithm identity", "algorithmic properties"} == set(e["factors"])


def test_training_refuses_too_little_data(table):
    with pytest.raises(train.NotEnoughData):
        train.train(table.head(10), full=False, log=lambda *_: None)


def test_quick_training_on_other_data_and_roundtrip(tmp_path):
    df, _ = loader.load([("lap", DATA / "sample_laptop_perf.csv")])
    t = features.config_table(analysis.aggregate(df))
    art, report = train.train(t, full=False, log=lambda *_: None)
    assert art["meta"]["n_configurations"] == 420 and "grid" in art["meta"]["bands"] and "threads_update_joint" in art["meta"]["bands"]
    path = tmp_path / "m.joblib"
    train.save(art, report, path, keep_backup=False)
    again = predict.load(path)
    q = pd.DataFrame([dict(algorithm="LL_LAZY", initial_size=1024, threads=8, workload=0, update_rate=40)])
    assert predict.predict(again, q)["predicted_mops"].iloc[0] == pytest.approx(predict.predict(art, q)["predicted_mops"].iloc[0])
    assert (tmp_path / "m.EVALUATION.md").exists()


def test_unreadable_model_falls_back_to_retraining(tmp_path):
    bad = tmp_path / "broken.joblib"
    bad.write_bytes(b"not a model")
    art = predict.load(bad)
    assert "retrained" in art["meta"]["loaded_from"] and art["meta"]["n_configurations"] == 1512


def test_deployed_model_uses_verified_properties(art):
    cols = art["meta"]["feature_columns"]
    assert art["meta"]["uses_properties"] and "search_locks" in cols and "is_LL_LAZY" in cols


def test_interval_kinds_and_coverage_are_reported(art):
    base = dict(algorithm="LL_LAZY", initial_size=1024, threads=8, workload=0, update_rate=10)
    q = pd.DataFrame([base, {**base, "threads": 12}, {**base, "threads": 12, "update_rate": 20},
                      {**base, "initial_size": 2048, "threads": 12}])
    r = predict.predict(art, q)
    assert list(r["interval_kind"]) == ["grid", "threads_interp", "threads_update_joint", "combination"]
    assert list(r["interval_calibrated"]) == [True, True, True, False]
    assert 85 <= r["interval_coverage_percent"].iloc[0] <= 95


def test_grid_band_coverage_is_close_to_nominal(art):
    b = art["meta"]["bands"]["grid"]
    assert b["coverage_testable"] and 85 <= b["coverage_percent"] <= 95


def test_grouped_shap_matches_the_shap_library(art):
    shap = pytest.importorskip("shap")
    m = art["model"]
    cfg = dict(algorithm="LL_OPTIK_GL", initial_size=2048, threads=24, workload=2, update_rate=80)
    phi, base = shapley.grouped(m, cfg, art["background"])
    fq, fb = m.features(pd.DataFrame([cfg])), m.features(art["background"])
    groups = shapley.feature_groups(list(fq.columns))
    names = list(groups)

    def f(Z):
        out = []
        for z in Z:
            rows = fb.copy()
            for j, n in enumerate(names):
                if z[j] == 1:
                    for c in groups[n]:
                        rows[c] = fq[c].iloc[0]
            out.append(m.predict_features(rows).mean())
        return np.array(out)
    sv = shap.explainers.Exact(f, shap.maskers.Independent(np.zeros((1, len(names))), max_samples=1))(np.ones((1, len(names))))
    assert np.allclose([phi[n] for n in names], sv.values[0], atol=1e-9)
    assert base == pytest.approx(float(sv.base_values[0]))


def test_per_property_shap_sums_to_grouped_total(art):
    cfg = dict(algorithm="LL_COUPLING", initial_size=1024, threads=16, workload=0, update_rate=40)
    e = predict.explain(art, cfg, detail=True)
    per = e["per_feature"]
    total = sum(v["log"] for v in per.values())
    assert total == pytest.approx(sum(e["log_contributions"].values()), abs=1e-6)  # efficiency holds for every permutation


def test_model_a_and_b_differ_only_in_properties(table):
    X, y = table[features.INPUTS], np.log(table["mops"].to_numpy())
    a = models.Hybrid(identity=True, properties=False).fit(X, y)
    b = models.Hybrid(identity=True, properties=True).fit(X, y)
    assert not any(c in a.columns_ for c in features.PROP_NAMES) and all(c in b.columns_ for c in features.PROP_NAMES)
    assert set(c for c in b.columns_ if c not in features.PROP_NAMES) == set(a.columns_)


def test_paired_comparison_requires_identical_rows():
    o = pd.DataFrame({"row": [0, 1, 2], "fold": "a", "y_log": [0.0, 0.0, 0.0], "p_log": [0.1, -0.1, 0.2]})
    r = evaluate.paired(o, o.assign(p_log=[0.05, -0.05, 0.1]))
    assert r["mean_diff_abs_log_error"] < 0 and r["b_closer_percent"] == 100
    with pytest.raises(ValueError):
        evaluate.paired(o, o.assign(row=[0, 1, 3]))


def test_save_backs_up_previous_model(tmp_path):
    df, _ = loader.load([("lap", DATA / "sample_laptop_perf.csv")])
    p = tmp_path / "m.joblib"
    p.write_bytes(b"old")
    (tmp_path / "m.EVALUATION.md").write_text("old report")
    dest = train.backup(p)
    assert (dest / "m.joblib").read_bytes() == b"old" and (dest / "m.EVALUATION.md").exists()
