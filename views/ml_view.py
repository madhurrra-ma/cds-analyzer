"""ML predictions section: the trained throughput model, its predictions, intervals, SHAP values and evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cds import charts, service
from cds.loader import WORKLOAD_NAMES
from cds.ml import features, predict, shapley, train

SCHEME_LABEL = train.SCHEME_LABEL
BAND_LABEL = train.BAND_LABEL
STATUS_SHORT = {"grid": "inside training data", "interp": "interpolated", "extrap": "extrapolated", "far": "far outside", "unsupported": "not predictable"}


@st.cache_resource(show_spinner="Loading the trained model…")
def bundled_model() -> dict:
    return predict.load()


def active_model() -> dict:
    if st.session_state.get("ml_use_user") and st.session_state.get("ml_user_art"):
        return st.session_state["ml_user_art"]
    return bundled_model()


@st.cache_data(show_spinner=False, max_entries=64)
def _record(fingerprint: str, config_items: tuple, detail: bool) -> dict:
    art = active_model()
    return service.prediction_record(art, dict(config_items), detail=detail)


def _wl(code) -> str:
    return WORKLOAD_NAMES.get(int(code), f"Workload {code}")


def _eval_table(results: dict, scores: dict, chosen: str) -> pd.DataFrame:
    rows = []
    for name in sorted(results, key=lambda k: scores[k]):
        r = {"Model": ("★ " if name == chosen else "") + name, "Selection score": scores[name]}
        for s, m in results[name].items():
            r[SCHEME_LABEL.get(s, s)] = m["typical_error_factor"]
        rows.append(r)
    return pd.DataFrame(rows)


def _shap_strip(sg: pd.DataFrame) -> go.Figure:
    groups = sorted(shapley.group_columns(sg), key=lambda g: sg[g].abs().mean())
    rng = np.random.default_rng(0)
    fig = go.Figure()
    for i, g in enumerate(groups):
        fig.add_trace(go.Scatter(
            x=np.log10(np.exp(sg[g])), y=i + rng.uniform(-0.28, 0.28, len(sg)), mode="markers", showlegend=False,
            marker=dict(size=6, color=np.log2(sg["input_initial_size"].astype(float)), colorscale="Viridis", opacity=0.75,
                        colorbar=dict(title="log2 size") if i == len(groups) - 1 else None, showscale=i == len(groups) - 1),
            customdata=np.column_stack([sg["input_algorithm"], sg["input_initial_size"], sg["input_threads"], np.exp(sg[g])]),
            hovertemplate="%{customdata[0]}, size %{customdata[1]}, %{customdata[2]} threads: ×%{customdata[3]:.2f}<extra>" + g + "</extra>"))
    ticks = [t for t in (-2, -1, -0.301, 0, 0.301, 1, 2)]
    fig.update_layout(height=60 * len(groups) + 90, margin=dict(l=10, r=10, t=10, b=40), plot_bgcolor="white", paper_bgcolor="white")
    fig.update_yaxes(tickvals=list(range(len(groups))), ticktext=groups, showgrid=False)
    fig.update_xaxes(tickvals=ticks, ticktext=[f"×{10 ** t:.3g}" for t in ticks], title="SHAP value: effect on predicted throughput",
                     zeroline=True, zerolinecolor="#9AA8B8", gridcolor="#E3E9F0")
    return fig


def render(ctx: dict) -> None:
    st.caption("**PREDICTED**: every number in this section comes from a model trained on benchmark data. Predictions are estimates "
               "with an interval, never measurements. Measured values are shown separately and labelled.")
    try:
        art = active_model()
    except predict.ModelUnavailable as e:
        st.error(f"No model is available: {e}")
        return
    meta, grid = art["meta"], art["meta"]["grid"]

    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        user_art = st.session_state.get("ml_user_art")
        c1.markdown(f"**Model in use:** {meta['model_name']}  \n"
                    f"Ridge regression learns the trend in log throughput; gradient boosting corrects its residuals. "
                    f"Features: configuration, algorithm identity{' and verified algorithmic properties' if meta.get('uses_properties') else ''}.  \n"
                    f"Trained on {meta['n_configurations']:,} configurations · {meta['trained_at'].replace('T', ' ')} · "
                    f"{'your upload' if art is user_art else 'cluster reference dataset'}")
        if meta.get("note"):
            c1.caption(meta["note"])
        if user_art:
            c2.toggle("Use the model trained on this upload", key="ml_use_user")
        if c2.button("Train a model on the current upload", help="Fits the deployed model family to your data, re-measures its errors "
                     "on held-out values and recalibrates the intervals. Takes about a minute."):
            try:
                with st.spinner("Training, validating and calibrating on your upload…"):
                    new_art, new_report = train.train(features.config_table(ctx["agg"]), full=False, log=lambda *_: None)
                    train.save(new_art, new_report, train.MODEL_DIR / "user_model.joblib", keep_backup=False)
                st.session_state.update(ml_user_art=new_art, ml_user_report=new_report, ml_use_user=True)
                st.cache_data.clear()
                st.rerun()
            except train.NotEnoughData as e:
                st.warning(str(e))

    # ------------------------------------------------------------ one prediction
    st.subheader("Predict throughput for a configuration")
    c = st.columns(5)
    algo = c[0].selectbox("Algorithm", grid["algorithm"], key="ml_algo")
    size = c[1].number_input("List size", 1, 10_000_000, int(ctx["size"]) if ctx["size"] else grid["initial_size"][0], key="ml_size")
    threads = c[2].number_input("Threads", 1, 512, min(int(max(grid["threads"])), 16), key="ml_threads")
    workload = c[3].selectbox("Workload", grid["workload"], format_func=_wl, key="ml_workload")
    update = c[4].number_input("Update rate (%)", 0, 100, 10, key="ml_update")
    config = {"algorithm": algo, "initial_size": int(size), "threads": int(threads), "workload": int(workload), "update_rate": int(update)}
    st.caption(f"Training data covers list sizes {grid['initial_size']}, threads {grid['threads']}, update rates {grid['update_rate']} %.")

    detail = st.toggle("Split the algorithm effect by individual property (sampled SHAP, about one second)", key="ml_detail",
                       value=False, disabled=not meta.get("uses_properties"))
    fp = meta.get("data_fingerprint", "") + meta["trained_at"]
    rec = _record(fp, tuple(sorted(config.items())), bool(detail))
    st.session_state["last_prediction"] = rec

    m = st.columns(4)
    m[0].metric("PREDICTED throughput", f"{rec['predicted_mops']:.3g} Mops/s")
    m[1].metric("Conformal interval (nominal 90 %)", f"{rec['low_mops']:.3g} to {rec['high_mops']:.3g}")
    cov = rec["interval_coverage_percent"]
    m[2].metric("Measured coverage of this interval type", f"{cov:.0f} %" if cov == cov else "not testable",
                help="How often intervals of this kind contained the measured value for held-out configurations, each tested against "
                     "an interval calibrated without it. Below 90 % means the interval is too narrow for genuinely new values.")
    m[3].metric("MEASURED value (if in training data)", f"{rec['measured_mops']:.3g} Mops/s" if rec["measured_mops"] is not None else "not measured")
    msg = f"**Training-data coverage: {predict.STATUS_TEXT[rec['status']]}** {rec['status_detail'].capitalize()}."
    {"grid": st.success, "interp": st.info, "extrap": st.warning, "far": st.error}.get(rec["status"], st.error)(msg)
    band = meta["bands"].get(rec["interval_kind"], {})
    st.caption(
        f"Interval type: **{BAND_LABEL.get(rec['interval_kind'], 'combination of new inputs')}**"
        + (f" (typical error for this kind of query: {band['typical_error_factor']:.2f}×)." if band else ".")
        + (" This combination of new inputs was not reproduced during validation, so the widest applicable interval is shown and "
           "its coverage is unknown." if not rec["interval_calibrated"] else "")
        + " Interval = split-conformal quantiles of held-out errors of the same kind of query.")

    left, right = st.columns(2)
    with left:
        st.markdown("**SHAP: why the model predicts this number**")
        sh = rec.get("shap")
        if sh:
            st.plotly_chart(charts.factor_bars(sh["factors"], {}), width="stretch")
            st.caption(f"Exact SHAP values on the deployed model's own features (checked against the `shap` library). Starting from the average "
                       f"prediction over the training data ({sh['baseline_mops']:.3g} Mops/s), each group multiplies it by the factor shown; "
                       f"together they give {sh['predicted_mops']:.3g} Mops/s. Teal raises the prediction, red lowers it. "
                       "This explains the model, not the hardware.")
            if sh.get("per_feature"):
                pf = {k: v for k, v in sh["per_feature"].items() if k.startswith("property:")}
                st.markdown("**Per-property SHAP values (sampled)**")
                st.dataframe(pd.DataFrame([{"Property": k[10:], "Factor": round(v["factor"], 3),
                                            "± (standard error, as factor)": f"×{np.exp(1.96 * v['se_log']):.3f}"}
                                           for k, v in sorted(pf.items(), key=lambda kv: -abs(kv[1]["log"]))]), width="stretch", hide_index=True)
                st.caption("Properties are fixed for each algorithm and overlap with the identity, so this split shows how the model assigns "
                           "credit among correlated features, not a measured effect of each property.")
    with right:
        st.markdown(f"**PREDICTED scaling: {algo}, size {int(size):,}, {_wl(workload)}, {int(update)} % updates**")
        tmax = max(int(max(grid["threads"])), int(threads))
        ts = sorted(set(list(range(1, 9)) + list(range(10, tmax + 1, 2)) + grid["threads"] + [int(threads)]))
        curve = predict.predict(art, pd.DataFrame([{**config, "threads": t} for t in ts]))
        tt = art["train_table"]
        pts = tt[(tt["algorithm"] == algo) & (tt["initial_size"] == int(size)) & (tt["workload"] == int(workload)) & (tt["update_rate"] == int(update))]
        st.plotly_chart(charts.prediction_curve(curve, pts, mark=int(threads)), width="stretch")
        st.caption("Line and band: ML prediction with its conformal interval. Squares: MEASURED values, shown only where this exact "
                   "configuration is in the training data.")

    # ------------------------------------------------------------ upload vs model
    st.subheader("Your measurements against the model")
    sel = ctx["sel"]
    if sel["speedup"].notna().any():
        tab = predict.speedup_table(art, sel.dropna(subset=["speedup"]))
        if len(tab):
            st.caption(f"Condition from the sidebar: {ctx['cond_label']}. Speedup is compared because absolute throughput differs between machines.")
            plot = tab.rename(columns={"measured_speedup": "speedup_user", "predicted_speedup": "speedup_ref"})
            st.plotly_chart(charts.versus_reference(plot, "MEASURED (your upload)", "PREDICTED (model)"), width="stretch")
            st.dataframe(tab.assign(status=tab["status"].map(STATUS_SHORT)).round(3), width="stretch", hide_index=True)
            st.caption("speedup_ratio = measured ÷ predicted. A ratio far from 1 means this run scales differently from what the model "
                       "learned; it does not say why.")
        else:
            st.info("None of the algorithms in this condition are known to the model.")
    else:
        st.info("This condition has no 1-thread run, so speedup cannot be compared.")

    # ------------------------------------------------------------ evaluation
    st.subheader("Model evaluation")
    is_user = art is st.session_state.get("ml_user_art")
    report = st.session_state.get("ml_user_report") if is_user else _bundled_report()
    if report:
        st.markdown("**Candidate models: typical error factor on held-out configurations** (1.10 = within 10 %; lower is better)")
        st.dataframe(_eval_table(report["results"], report["scores"], meta["model_name"]).round(3), width="stretch", hide_index=True)
        st.caption("Each 'unseen' column removes every configuration with one value of that input from training. The selection score "
                   "(unseen size, thread count and update rate combined) chose the model; candidates within 1 % are tied and resolved "
                   "in favour of Model B. Random-split accuracy was not used to choose.")
    st.markdown("**Prediction intervals: nominal 90 %, measured coverage**")
    st.dataframe(pd.DataFrame([{"Kind of query": BAND_LABEL.get(k, k), "Interval factors": f"{np.exp(v['lo']):.2f}× to {np.exp(v['hi']):.2f}×",
                                "Measured coverage": f"{v['coverage_percent']:.0f} %" if v.get("coverage_testable") else "not testable",
                                "Held-out groups": v["n_groups"], "Typical error": f"{v['typical_error_factor']:.2f}×"}
                               for k, v in meta["bands"].items()]), width="stretch", hide_index=True)
    st.caption("Coverage is measured by leaving out one held-out group at a time and calibrating on the rest. Where it is below 90 %, "
               "the interval is too narrow for genuinely new values; it is shown, not hidden.")
    if "shap_global" in art:
        st.markdown("**SHAP summary over 150 training configurations**")
        st.plotly_chart(_shap_strip(art["shap_global"]), width="stretch")
        st.caption("One dot per configuration and feature group; colour = list size. List size dominates because throughput falls roughly "
                   "in proportion to it.")

    exp = _feature_experiment()
    if exp:
        with st.expander("Do algorithmic properties improve accuracy? Model A vs Model B", expanded=False):
            A, B = "A: configuration + identity (baseline)", "B: configuration + identity + properties (extended)"
            rows = []
            for n, res in exp["feature_sets"].items():
                rows.append({"Feature set": n, **{SCHEME_LABEL[s]: round(res[s]["typical_error_factor"], 3) for s in res}})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            pr = exp["paired_B_vs_A"]
            st.dataframe(pd.DataFrame([{"Scheme": SCHEME_LABEL[s], "Mean |log error| B − A": round(p["mean_diff_abs_log_error"], 4),
                                        "95 % interval": f"{p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f}", "B closer": f"{p['b_closer_percent']:.0f} %"}
                                       for s, p in pr.items()]), width="stretch", hide_index=True)
            d = exp["design"]
            st.markdown(f"- The {d['n_algorithms']} algorithms have {d['distinct_property_vectors']} distinct property vectors (rank "
                        f"{d['rank_intercept_plus_properties']} with an intercept), so properties re-express the identity exactly.\n"
                        "- **For known algorithms, properties give no practical accuracy gain** (differences below 0.3 %).\n"
                        "- **For a held-out algorithm** they help when its properties occur in other algorithms, and fail badly when it has "
                        "a property no other algorithm has (LL_COUPLING's locked search).\n"
                        "- Model B is deployed because it is tied with A on accuracy and lets SHAP express the algorithm effect in terms of "
                        "verified synchronization properties.\n\nFull tables, ablations and per-algorithm results: `docs/MODEL_COMPARISON.md`.")
    plots = train.MODEL_DIR / "throughput_model_plots"
    if not is_user and plots.exists():
        with st.expander("Evaluation plots"):
            for name, cap in (("model_comparison.png", "Typical error of every candidate model, by validation scheme."),
                              ("predicted_vs_measured.png", "Selected model: predictions for configurations it did not see. "
                               "Last panel: the earlier Random Forest on unseen list sizes."),
                              ("shap_summary.png", "SHAP summary of the deployed model.")):
                if (plots / name).exists():
                    st.image(str(plots / name), caption=cap)
    with st.expander("Limits, and how to retrain"):
        st.markdown(
            "- **Three list sizes only.** Each unseen-size test rests on two training sizes; more sizes would tighten the intervals.\n"
            "- **One machine.** Absolute throughput does not carry over to other hardware; relative behaviour carries over better.\n"
            "- **Known algorithms only.** See the Model A vs B results above.\n"
            "- **Hardware counters are not inputs.** They are measured during a run, so they do not exist for a configuration not yet run.\n\n"
            "**Retrain from the command line.** The previous model is copied to `models/backup_<date>/` automatically before it is replaced:")
        st.code("python -m cds.ml.train --data data/reference_cluster.csv new_runs.csv", language="bash")
        st.code("python -m cds.ml.experiments", language="bash")


@st.cache_data(show_spinner=False)
def _bundled_report() -> dict | None:
    p = Path(train.MODEL_DIR / "throughput_model.evaluation.json")
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return {"results": r["results"], "scores": r["scores"]}


@st.cache_data(show_spinner=False)
def _feature_experiment() -> dict | None:
    p = Path(train.MODEL_DIR / "feature_experiment.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
