"""Report section: one exportable document with every part labelled by its origin."""
from __future__ import annotations

import streamlit as st

from cds import compare, report as rep, rules

from . import ml_view


def render(ctx: dict) -> None:
    st.caption("A single document with the measured results, rule-based findings, the latest ML prediction and the latest "
               "LLM interpretation from this session, each labelled by where it comes from.")
    m = compare.matched(ctx["agg"], ctx["ref"])
    comparison = compare.summary(m, compare.ranking_agreement(m)) if not ctx["is_reference"] else None
    prediction = st.session_state.get("last_prediction")
    explanation = st.session_state.get("explanation")
    try:
        meta = ml_view.active_model()["meta"]
    except Exception:
        meta = None
    c = st.columns(3)
    c[0].metric("Rule-based findings", len(ctx["findings"]))
    c[1].metric("ML prediction", "included" if prediction else "none yet")
    c[2].metric("LLM interpretation", "included" if explanation and explanation.get("ok") else "none yet")
    md = rep.build_markdown(source=ctx["source_name"], report=ctx["report"], overview=ctx["ov"], condition_label=ctx["cond_label"],
                            selection=ctx["sel"], findings=ctx["findings"], recommendations=rules.recommendations(ctx["agg"]),
                            comparison=comparison, prediction=prediction, model_meta=meta, explanation=explanation)
    d = st.columns(2)
    d[0].download_button("Download report (.html)", rep.to_html(md).encode("utf-8"), "analysis_report.html", "text/html", type="primary")
    d[1].download_button("Download report (.md)", md.encode("utf-8"), "analysis_report.md", "text/markdown")
    st.divider()
    st.markdown(md)
