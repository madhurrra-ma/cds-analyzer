import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cds import analysis, compare, loader, report as rep, rules
from cds.llm import config, evidence, explain

DATA = Path(__file__).parent.parent / "data"

GOOD = "\n".join(f"## {s}\n- **MEASURED**: throughput peaks at 8 threads for the selected condition [E2]." for s in explain.SECTIONS)


class FakeClient:
    def __init__(self, text=GOOD, error=None):
        self.text, self.error, self.calls = text, error, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], model=kw["model"],
                               stop_reason="end_turn", usage=SimpleNamespace(input_tokens=10, output_tokens=20))


@pytest.fixture(autouse=True)
def _no_cache():
    explain._CACHE.clear()


@pytest.fixture(scope="module")
def ctx():
    df, report = loader.load([("lap", DATA / "sample_laptop_perf.csv")])
    agg = analysis.aggregate(df)
    return report, analysis.overview(df, agg), agg


@pytest.fixture(scope="module")
def items(ctx):
    report, ov, agg = ctx
    return evidence.build(report=report, overview=ov, agg=agg, condition=dict(initial_size=1024, workload=0, update_rate=40),
                          findings=rules.findings(agg), decomposition=analysis.scaling_decomposition(agg))


S = {"configured": True, "api_key": "k", "model": "test-model", "max_tokens": 500}


def test_evidence_is_typed_and_numbered(items):
    assert [i["id"] for i in items] == [f"E{n}" for n in range(1, len(items) + 1)]
    kinds = {i["kind"] for i in items}
    assert {"MEASURED", "RULE", "SOURCE-FACT"} <= kinds and "USER-SOURCE" not in kinds
    assert any("linkedlist_coupling.h:51-77" in i["text"] for i in items)
    assert "np.int64" not in evidence.render(items)


def test_missing_inputs_are_declared(items, ctx):
    assert any(m.startswith("source code") for m in evidence.missing(items))
    report, ov, agg = ctx
    more = evidence.build(report=report, overview=ov, agg=agg, condition=dict(initial_size=1024, workload=0, update_rate=40),
                          findings=[], source_code={"list.h": "struct node {};"}, perf_text="50% lock_acquire")
    assert not {"function-level profile (perf record / perf report)"} & set(evidence.missing(more))
    assert not any(m.startswith("source code") for m in evidence.missing(more))
    assert "Not provided:" in explain.user_prompt(items)


def test_no_key_is_reported_not_raised(items):
    r = explain.explain(items, settings={**S, "configured": False, "api_key": ""})
    assert r == {"ok": False, "kind": "not_configured", "message": r["message"]} and "API key" in r["message"]


def test_successful_call_and_prompt_contents(items):
    c = FakeClient()
    r = explain.explain(items, "why does LL_COUPLING not scale?", client=c, settings=S)
    assert r["ok"] and r["warnings"] == [] and r["status"] == "ok" and r["model"] == "test-model"
    sent = c.calls[0]
    assert "hypothesis" in sent["system"].lower() and "Insufficient data" in sent["system"]
    assert "[E1] (MEASURED)" in sent["messages"][0]["content"] and "LL_COUPLING not scale" in sent["messages"][0]["content"]
    assert "k" != sent["messages"][0]["content"]  # the key is never part of the prompt


def test_answer_is_checked(items):
    bad = explain.explain(items, client=FakeClient("## Performance explanation\nIt is slow [E999]."), settings=S)
    assert bad["ok"] and any("E999" in w for w in bad["warnings"]) and any("Missing section" in w for w in bad["warnings"])
    nocite = explain.explain(items, client=FakeClient(GOOD.replace(" [E2]", "")), settings=S, use_cache=False)
    assert any("Cites no evidence" in w for w in nocite["warnings"]) and nocite["status"] == "rejected"


def test_api_failure_becomes_a_message(items):
    r = explain.explain(items, client=FakeClient(error=RuntimeError("boom sk-ant-secret")), settings=S)
    assert not r["ok"] and r["kind"] == "api" and "sk-ant" not in r["message"]


def test_real_sdk_rejects_a_bad_key_cleanly():
    """Uses the real SDK with an invalid key and a one-word prompt; no project data is sent."""
    pytest.importorskip("anthropic")
    tiny = [{"id": "E1", "kind": "MEASURED", "title": "t", "text": "x"}]
    r = explain.explain(tiny, settings={"configured": True, "api_key": "sk-ant-invalid", "model": "claude-haiku-5-5", "max_tokens": 500})
    assert not r["ok"] and r["kind"] in ("auth", "connection")


def test_env_file_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))   # nothing set here leaks into other tests
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CDS_LLM_MODEL", "CDS_LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / ".env"
    f.write_text("# comment\nANTHROPIC_API_KEY = 'sk-ant-abc123'\nCDS_LLM_MODEL=claude-haiku-5-5\n")
    config.load_env_file(f)
    s = config.settings()
    assert s["configured"] and s["model"] == "claude-haiku-5-5"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-key-here")
    assert not config.settings()["configured"]


def test_report_labels_every_origin(ctx):
    report, ov, agg = ctx
    sel = agg[(agg["initial_size"] == 1024) & (agg["workload"] == 0) & (agg["update_rate"] == 40)]
    pred = {"config": dict(algorithm="LL_LAZY", initial_size=2048, threads=16, workload=0, update_rate=10), "predicted_mops": 3.5,
            "low_mops": 2.7, "high_mops": 7.2, "status_text": "Between measured values", "status_detail": "list size", "measured_mops": None,
            "factors": {"List size": 0.43}}
    meta = {"model_name": "Hybrid", "n_configurations": 1512, "trained_at": "2026-11-15"}
    expl = {"ok": True, "model": "m", "warnings": ["w"], "text": GOOD}
    md = rep.build_markdown(source="x", report=report, overview=ov, condition_label="c", selection=sel, findings=rules.findings(agg),
                            recommendations=rules.recommendations(agg), comparison=None, prediction=pred, model_meta=meta, explanation=expl)
    for label in ("(measured)", "fixed rules, not AI", "ML prediction (trained model)", "LLM interpretation (generated text)", "PREDICTED throughput"):
        assert label in md
    assert "### Performance explanation" in md  # model headings pushed below the report's own
    page = rep.to_html(md)
    assert page.startswith("<!doctype html>") and "<table>" in page and "<h2>" in page and "<script" not in page
    empty = rep.build_markdown(source="x", report=report, overview=ov, condition_label="c", selection=sel, findings=[],
                               recommendations=rules.recommendations(agg), comparison=None, prediction=None, model_meta=None, explanation=None)
    assert "No prediction was made" in empty and "No explanation was generated" in empty


def _items_with_source(ctx):
    report, ov, agg = ctx
    src = "struct node {\n  int key;\n  lock_t lock;\n};\nvoid insert() {\n  LOCK(&pred->lock);\n}\n"
    return evidence.build(report=report, overview=ov, agg=agg, condition=dict(initial_size=1024, workload=0, update_rate=40),
                          findings=[], source_code={"list.h": src}, perf_text=open(Path(__file__).parent / "fixtures" / "perf_report_sample.txt").read())


def test_source_is_line_numbered_and_perf_is_parsed(ctx):
    items = _items_with_source(ctx)
    src = next(i for i in items if i["kind"] == "USER-SOURCE")
    assert "   6|   LOCK(&pred->lock);" in src["text"] and src["n_lines"] == 7
    perf = next(i for i in items if i["kind"] == "USER-PERF")
    assert "parsed" in perf["title"] and "lock / spin wait" in perf["text"]


def test_validation_flags_invented_numbers_and_bad_line_refs(ctx):
    items = _items_with_source(ctx)
    good = GOOD + "\n- **HYPOTHESIS** (medium): the lock at list.h:6 is taken per insert [E2]."
    v = explain.validate(good, items)
    assert v["status"] == "ok", v["warnings"]
    bad = GOOD + "\n- **MEASURED**: throughput was 123.456 Mops/s [E2]; see list.h:99 and src/algorithms/linkedlist_lazy.h:170."
    v = explain.validate(bad, items)
    assert v["status"] == "flagged" and "123.456" in v["ungrounded_numbers"]
    assert "list.h:99" in v["bad_line_refs"] and "src/algorithms/linkedlist_lazy.h:170" in v["bad_line_refs"]
    ok_fact = GOOD + "\n- **HYPOTHESIS** (low): see src/algorithms/linkedlist_lazy.h:146 [E2]."
    assert not explain.validate(ok_fact, items)["bad_line_refs"]


def test_unknown_citations_are_marked_and_many_are_rejected(items):
    v = explain.validate(GOOD + "\n- **MEASURED**: x [E900].", items)
    assert v["status"] == "flagged" and "E900 ⚠ not in evidence" in v["display_text"]
    many = GOOD + "".join(f"\n- **MEASURED**: x [E{900 + k}]." for k in range(4))
    assert explain.validate(many, items)["status"] == "rejected"


def test_unlabelled_statements_are_flagged(items):
    text = "\n".join(f"## {s}\nThe throughput of every algorithm is lower at high thread counts here [E2]." for s in explain.SECTIONS)
    assert any("label" in w for w in explain.validate(text, items)["warnings"])


def test_cache_avoids_a_second_api_call(items):
    c = FakeClient()
    first = explain.explain(items, "q", client=c, settings=S)
    second = explain.explain(items, "q", client=c, settings=S)
    assert len(c.calls) == 1 and not first["cached"] and second["cached"]


class FakeGemini:
    """Mimics google.genai.Client: client.models.generate_content(model=, contents=, config=)."""

    def __init__(self, text=GOOD, error=None, finish="STOP"):
        self.text, self.error, self.finish, self.calls = text, error, finish, []
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text, model_version="gemini-test", candidates=[SimpleNamespace(finish_reason=self.finish)],
                               usage_metadata=SimpleNamespace(prompt_token_count=11, candidates_token_count=22))


G = {"provider": "gemini", "configured": True, "api_key": "k", "model": "gemini-flash-latest", "max_tokens": 8000, "key_name": "GEMINI_API_KEY"}


def test_gemini_call_and_validation(items):
    c = FakeGemini()
    r = explain.explain(items, "why?", client=c, settings=G)
    assert r["ok"] and r["status"] == "ok" and r["provider"] == "gemini" and r["usage"]["output_tokens"] == 22
    cfg = c.calls[0]["config"]
    assert "hypothesis" in cfg["system_instruction"].lower() and cfg["max_output_tokens"] == 8000
    assert "[E1] (MEASURED)" in c.calls[0]["contents"]


def test_gemini_truncation_and_errors(items):
    r = explain.explain(items, client=FakeGemini(finish="FinishReason.MAX_TOKENS"), settings=G, use_cache=False)
    assert r["status"] == "flagged" and any("cut off" in w for w in r["warnings"])
    err = type("ClientError", (Exception,), {})("400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key.")
    err.code = 400
    bad = explain.explain(items, client=FakeGemini(error=err), settings=G, use_cache=False)
    assert bad == {"ok": False, "kind": "auth", "message": bad["message"]} and "GEMINI_API_KEY" in bad["message"]
    nf = type("ClientError", (Exception,), {})("404 model not found"); nf.code = 404
    assert explain.explain(items, client=FakeGemini(error=nf), settings=G, use_cache=False)["kind"] == "model"


def test_provider_selection(monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CDS_LLM_MODEL", "CDS_LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, "load_env_file", lambda *a, **k: None)
    s = config.settings()
    assert s["provider"] == "gemini" and not s["configured"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    assert config.settings()["provider"] == "anthropic"
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-x")
    s = config.settings()
    assert s["provider"] == "gemini" and s["model"] == "gemini-flash-latest" and s["key_name"] == "GEMINI_API_KEY"
    monkeypatch.setenv("CDS_LLM_PROVIDER", "anthropic")
    assert config.settings()["provider"] == "anthropic"


def test_real_gemini_sdk_rejects_a_bad_key_cleanly():
    """Uses the real google-genai SDK with an invalid key and a one-word prompt; no project data is sent."""
    pytest.importorskip("google.genai")
    tiny = [{"id": "E1", "kind": "MEASURED", "title": "t", "text": "x"}]
    r = explain.explain(tiny, settings={**G, "api_key": "invalid-key", "max_tokens": 500}, use_cache=False)
    assert not r["ok"] and r["kind"] in ("auth", "connection")


def test_env_file_saved_by_notepad_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CDS_LLM_PROVIDER", "CDS_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / ".env"
    f.write_bytes("GEMINI_API_KEY=AIzaTest123\r\n".encode("utf-8-sig"))      # UTF-8 with BOM, key on the first line
    config.load_env_file(f)
    assert config.settings()["configured"]
    monkeypatch.delenv("GEMINI_API_KEY")
    f.write_bytes("GEMINI_API_KEY=AIzaTest456\r\n".encode("utf-16"))        # Notepad "Unicode"
    config.load_env_file(f)
    assert config.settings()["api_key"] == "AIzaTest456"
    st = config.env_file_status(f)
    assert st["exists"] and st["names"] == ["GEMINI_API_KEY"] and not st["placeholder"]
    f.write_text("GEMINI_API_KEY=your-key-here\n")
    assert config.env_file_status(f)["placeholder"] == ["GEMINI_API_KEY"]


def test_gemini_model_not_found_lists_usable_models(items):
    nf = type("ClientError", (Exception,), {})("404 NOT_FOUND"); nf.code = 404
    c = FakeGemini(error=nf)
    c.list = lambda: [SimpleNamespace(name="models/gemini-9-flash", supported_actions=["generateContent"]),
                      SimpleNamespace(name="models/gemini-9-pro", supported_actions=["generateContent"]),
                      SimpleNamespace(name="models/text-embedding-9", supported_actions=["embedContent"])]
    r = explain.explain(items, client=c, settings=G, use_cache=False)
    assert r["kind"] == "model" and "gemini-9-flash, gemini-9-pro" in r["message"] and "embedding" not in r["message"]
