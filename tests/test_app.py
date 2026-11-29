"""Runs the whole page headlessly (Streamlit's own test harness) and checks nothing raises."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=180)
    at.run()
    return at


def _texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [s.value for s in at.subheader])


def test_page_opens_on_the_hardware_dataset(app):
    assert not app.exception, [e.value for e in app.exception]
    labels = {m.label for m in app.metric}
    assert {"Runs used", "PREDICTED throughput", "Rule-based findings"} <= labels
    text = _texts(app)
    for marker in ("Measured results and rule-based findings", "PREDICTED", "LLM-generated interpretation"):
        assert marker in text


def test_prediction_changes_with_inputs_and_flags_extrapolation(app):
    before = next(m.value for m in app.metric if m.label == "PREDICTED throughput")
    app.number_input(key="ml_size").set_value(65536).run()
    assert not app.exception, [e.value for e in app.exception]
    after = next(m.value for m in app.metric if m.label == "PREDICTED throughput")
    assert before != after
    assert any("extrapolating" in w.value for w in app.warning)


def test_explanation_is_disabled_without_a_key(app, monkeypatch, tmp_path):
    from cds.llm import config
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)   # never read the developer's real .env
    app.run()
    assert any("No API key is configured" in i.value for i in app.info)
    button = next(b for b in app.button if b.label == "Generate explanation")
    assert button.disabled


def test_two_bundled_datasets_cluster_and_laptop(app):
    assert app.sidebar.radio[0].options == ["PARAM Ananta cluster", "Laptop"]
    app.sidebar.radio[0].set_value("Laptop").run()
    assert not app.exception, [e.value for e in app.exception]
    assert next(m.value for m in app.metric if m.label == "Runs used") == "1,260"
    app.sidebar.radio[0].set_value("PARAM Ananta cluster").run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Runs used") == "13,608", [e.value for e in app.exception]
    assert next(m.value for m in app.metric if m.label == "Runs used") == "13,608"
    assert next(m.value for m in app.metric if m.label == "Algorithms") == "6"
    assert next(m.value for m in app.metric if m.label == "Runs per configuration") == "9"
    titles = [s.value for s in app.subheader]
    assert "Instructions per cycle (IPC)" in titles and "Branch miss rate (branch misses ÷ branches)" in titles
