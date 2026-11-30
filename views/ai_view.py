"""AI explanation section: sends the computed evidence to the language model, validates the answer, and shows both."""
from __future__ import annotations

import streamlit as st

from cds import service
from cds.llm import config, evidence, explain, limits
from cds.ml import predict

from . import ml_view


@st.cache_resource
def _daily_counter() -> limits.DailyCounter:
    """One counter for the whole app process, shared by every visitor."""
    return limits.DailyCounter()

STATUS_BOX = {"ok": st.success, "flagged": st.warning, "rejected": st.error}
STATUS_TEXT = {"ok": "Passed every automatic check.",
               "flagged": "Shown with warnings: some checks failed. Unsupported citations are marked in the text.",
               "rejected": "Rejected: the answer failed the citation checks badly enough that it is not shown as an explanation."}


def build_evidence(ctx: dict, include_model: bool, include_prediction: bool, focus, source_files, perf_file) -> list[dict]:
    art = None
    if include_model:
        try:
            art = ml_view.active_model()
        except predict.ModelUnavailable:
            art = None
    data = {"agg": ctx["agg"], "report": ctx["report"], "overview": ctx["ov"], "is_reference": ctx["is_reference"]}
    source = {f.name: f.getvalue().decode("utf-8", errors="replace") for f in (source_files or [])}
    perf = perf_file.getvalue().decode("utf-8", errors="replace") if perf_file else None
    pred = st.session_state.get("last_prediction") if include_prediction else None
    return service.evidence_for(data, ctx["ref"], {"initial_size": ctx["size"], "workload": ctx["workload"], "update_rate": ctx["update"]},
                                art=art, include_model=include_model, prediction=pred, focus=list(focus or []),
                                system=ctx.get("system"), source_code=source or None, perf_text=perf, findings=ctx["findings"])


def render(ctx: dict) -> None:
    st.caption("**LLM-generated interpretation**: text here is written by a language model (Google Gemini) from evidence the tool already computed. It can be wrong. "
               "Every statement must cite an evidence item and carry a MEASURED, PREDICTED or HYPOTHESIS label; the backend checks this.")
    s = config.settings()
    if s["configured"]:
        st.success(f"{s['provider_name']} is configured (model: {s['model']}). The key stays on the server and is never sent to the browser.")
    elif config.on_streamlit_cloud():
        st.info("No API key is configured, so explanations cannot be generated in this public demo. Everything else in the app works without it.\n\n"
                "To try explanations, run the app on your own computer with a Gemini key (see the README), or, if you deploy your own copy "
                "on Streamlit Community Cloud, add `GEMINI_API_KEY = \"your key\"` in the app's **Settings → Secrets**.")
    else:
        st.info(f"No API key is configured, so explanations cannot be generated yet. Everything else in the app works without it.\n\n"
                f"To enable Gemini: create a key at aistudio.google.com (Get API key), copy `.env.example` to `.env` next to "
                f"`app.py`, put the key after `GEMINI_API_KEY=`, and restart the app.")
        es = config.env_file_status()
        if not es["exists"]:
            other = [f for f in es["files_nearby"] if f != ".env.example"]
            st.warning(f"No file named `.env` was found in `{config.ROOT}` (the folder with app.py)."
                       + (f" Found instead: {', '.join(other)}. Windows may have saved it as `.env.txt`; rename it to `.env`." if other else ""))
        elif not any(n in es["names"] for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY")):
            st.warning("`.env` was found but contains no `GEMINI_API_KEY=` line. Variable names found: "
                       + (", ".join(f"`{n}`" for n in es["names"]) or "none") + ".")
        elif es["placeholder"]:
            st.warning("`.env` was found, but " + ", ".join(f"`{n}`" for n in es["placeholder"])
                       + " still has no real value (empty or `your-key-here`). Paste your key after the `=` and save.")

    st.subheader("1. What should be explained?")
    c1, c2 = st.columns([3, 2])
    preset = c1.selectbox("Question", ["(general explanation of the selected condition)"] + explain.PRESET_QUESTIONS + ["Custom question…"], key="ai_preset")
    question = None
    if preset == "Custom question…":
        question = c1.text_input("Your question", key="ai_question", max_chars=600)
    elif not preset.startswith("("):
        question = preset
    focus = c2.multiselect("Algorithms to compare directly (optional, first two are put side by side)", ctx["ov"]["algorithms"],
                           key="ai_focus", max_selections=4)

    st.subheader("2. Evidence")
    c1, c2 = st.columns(2)
    include_model = c1.checkbox("Include ML predicted speedup for this condition", value=True, key="ai_model")
    pred = st.session_state.get("last_prediction")
    include_pred = c1.checkbox("Include the prediction and SHAP values from section B"
                               + (f" ({pred['config']['algorithm']}, {pred['config']['threads']} threads)" if pred else " (none made yet)"),
                               value=bool(pred), disabled=not pred, key="ai_pred")
    source_files = c2.file_uploader("Source code (optional; cited as file:line)", type=["h", "hpp", "c", "cc", "cpp", "txt"],
                                    accept_multiple_files=True, key="ai_source",
                                    help="Passed to the language model with line numbers. The tool itself does no static analysis of uploaded code.")
    perf_file = c2.file_uploader("perf output (optional): `perf report --stdio` or `perf stat` text", type=["txt", "log"], key="ai_perf")

    items = build_evidence(ctx, include_model, include_pred, focus, source_files, perf_file)
    gaps = evidence.missing(items)
    st.caption(f"Condition analysed: {ctx['cond_label']} (change it in the sidebar). {len(items)} evidence items. "
               + ("Not provided: " + "; ".join(gaps) + ". The model is told these are missing and must answer 'Insufficient data' instead of guessing."
                  if gaps else "All optional inputs provided."))
    with st.expander("Inspect the evidence that will be sent (this text, and nothing else from your files, goes to the model provider)"):
        for it in items:
            st.markdown(f"**[{it['id']}] {it['kind']}: {it['title']}**")
            st.code(it["text"][:3500] + ("\n… (shortened in this preview)" if len(it["text"]) > 3500 else ""), language="text")

    st.subheader("3. Explanation")
    key = (ctx["data_id"], ctx["cond_label"], question, tuple(focus), len(items))
    lim, daily = limits.settings(), _daily_counter()
    allowed, limit_text = limits.check(st.session_state.get("ai_calls", 0), daily.used(), lim)
    if s["configured"] and limit_text:
        (st.caption if allowed else st.warning)(limit_text)
    if st.button("Generate explanation", type="primary", disabled=not (s["configured"] and allowed)):
        with st.spinner(f"Asking {s['provider_name']}… this can take up to a minute."):
            result = explain.explain(items, question)
        if limits.counts_against_limit(result):
            st.session_state["ai_calls"] = st.session_state.get("ai_calls", 0) + 1
            daily.add()
        result["key"], result["evidence"] = key, items
        st.session_state["explanation"] = result
        st.rerun()  # refresh the remaining-count line above the button

    result = st.session_state.get("explanation")
    if not result:
        return
    if result.get("key") != key:
        st.warning("The explanation below was generated for different data, condition, question or evidence. Generate again to refresh it.")
    if not result["ok"]:
        st.error(result["message"])
        return
    STATUS_BOX[result["status"]](f"**Automatic validation: {result['status'].upper()}.** {STATUS_TEXT[result['status']]}")
    for w in result["warnings"]:
        st.markdown(f"- {w}")
    st.caption(f"{result['model']} · {result['usage'].get('input_tokens') or '?'} tokens in, {result['usage'].get('output_tokens') or '?'} out"
               + (" · reused from cache, no new API call" if result.get("cached") else f" · {result.get('seconds', '?')} s"))
    if result["status"] == "rejected":
        with st.expander("Show the rejected text anyway (unverified)"):
            st.markdown(result["display_text"])
    else:
        st.markdown(result["display_text"])
    cited = result.get("validation", {}).get("cited", [])
    if cited:
        with st.expander(f"Evidence cited in this answer ({len(cited)} items)"):
            by_id = {i["id"]: i for i in result["evidence"]}
            for cid in cited:
                it = by_id[cid]
                st.markdown(f"**[{cid}] {it['kind']}: {it['title']}**")
                st.code(it["text"][:2500], language="text")
    st.download_button("Download explanation (.md)", result["text"].encode("utf-8"), "ai_explanation.md", "text/markdown")
