"""Build the evidence pack sent to the language model.

Every item has an id (E1, E2, ...) and a type, so each statement in the answer can be traced to what it
rests on, and the backend can check every citation. Types:
  MEASURED     numbers computed from the uploaded benchmark
  RULE         a fixed rule in this tool that fired on those numbers
  PREDICTED    output of the trained throughput model: prediction, interval, coverage, SHAP values
  SOURCE-FACT  algorithm property verified in the ASCYLIB-Cpp source, with file and line references
  USER-SOURCE  source code the user uploaded, with line numbers
  USER-PERF    profiler output the user uploaded (parsed table when the format is recognised)
  SYSTEM       machine description
"""
from __future__ import annotations

import pandas as pd

from .. import algo_properties as ap
from .. import perfparse
from ..loader import WORKLOAD_NAMES

MAX_SOURCE_LINES = 400
MAX_PERF_CHARS = 8000
KINDS = ["MEASURED", "RULE", "PREDICTED", "SOURCE-FACT", "USER-SOURCE", "USER-PERF", "SYSTEM"]


def _wl(code) -> str:
    return WORKLOAD_NAMES.get(int(code), f"workload {code}")


def _csv(df: pd.DataFrame, digits: int = 4) -> str:
    return df.to_csv(index=False, float_format=f"%.{digits}g").strip()


def number_source(name: str, text: str) -> tuple[str, int]:
    """Prefix every line with its number so the model can cite name:line. Returns (text, total lines)."""
    lines = text.splitlines()
    shown = lines[:MAX_SOURCE_LINES]
    body = "\n".join(f"{i + 1:4d}| {l}" for i, l in enumerate(shown))
    if len(lines) > len(shown):
        body += f"\n… truncated after line {len(shown)} of {len(lines)}"
    return body, len(lines)


def build(*, report: dict, overview: dict, agg: pd.DataFrame, condition: dict, findings: list[dict],
          comparison: dict | None = None, decomposition: pd.DataFrame | None = None,
          model_rows: pd.DataFrame | None = None, model_meta: dict | None = None, prediction: dict | None = None,
          focus: list | None = None, system: dict | None = None, source_code: dict[str, str] | None = None,
          perf_text: str | None = None) -> list[dict]:
    items: list[dict] = []

    def add(kind: str, title: str, text: str, **extra) -> None:
        items.append({"id": f"E{len(items) + 1}", "kind": kind, "title": title, "text": text.strip(), **extra})

    add("MEASURED", "Dataset overview",
        f"{report['rows_used']} runs used, {report['configurations']} configurations, {report['min_reps']}-{report['max_reps']} repetitions each. "
        f"Algorithms: {', '.join(overview['algorithms'])}. List sizes: {overview['sizes']}. Threads: {overview['threads']}. "
        f"Workloads: {[_wl(w) for w in overview['workloads']]}. Update rates (%): {overview['update_rates']}. "
        f"Median run-to-run variation (CV): {overview['median_cv_percent']:.1f} %; {overview['noisy_share_percent']:.0f} % of configurations vary by more than 10 %. "
        f"Hardware counters present: {', '.join(report['counters']) or 'none'}."
        + (f" Counters ignored because every value is zero: {', '.join(report['empty_counters'])}." if report.get("empty_counters") else ""))

    sel = agg[(agg["initial_size"] == condition["initial_size"]) & (agg["workload"] == condition["workload"])
              & (agg["update_rate"] == condition["update_rate"])].sort_values(["algorithm", "threads"])
    label = f"list size {condition['initial_size']}, {_wl(condition['workload'])} workload, {condition['update_rate']} % updates"
    add("MEASURED", f"Throughput and speedup for the condition under analysis ({label})",
        "mops = mean throughput in million operations per second; speedup is relative to 1 thread of the same algorithm; "
        "efficiency = speedup / threads.\n" + _csv(sel[["algorithm", "threads", "mops", "cv_percent", "speedup", "efficiency"]]))

    if focus and len(focus) >= 2:
        f = sel[sel["algorithm"].isin(focus)].pivot_table(index="threads", columns="algorithm", values="mops")
        if len(f.columns) >= 2:
            a, b = focus[0], focus[1]
            if a in f.columns and b in f.columns:
                f[f"{a} / {b}"] = f[a] / f[b]
            add("MEASURED", f"Algorithm comparison requested by the user: {', '.join(focus)} ({label})",
                "Throughput in Mops/s by thread count; the last column is the ratio of the first two algorithms.\n" + _csv(f.reset_index()))

    hw = [c for c in ["ipc", "cache_miss_rate", "cache_misses_per_op", "cycles_per_op", "instructions_per_op", "branch_miss_rate",
                      "branch_misses_per_op", "cpu_frequency_ratio", "page_faults_per_s", "context_switches_per_s", "cpu_migrations_per_s",
                      "llc_load_miss_rate", "l1d_load_miss_rate"] if c in sel.columns and sel[c].notna().any()]
    if hw:
        add("MEASURED", f"Hardware counters for the same condition ({label})",
            "From perf counters over the whole process, including building the list, so per-operation values are approximate. "
            "ipc = instructions per cycle.\n" + _csv(sel[["algorithm", "threads"] + hw]))
    if decomposition is not None and len(decomposition):
        d = decomposition[(decomposition["initial_size"] == condition["initial_size"]) & (decomposition["workload"] == condition["workload"])
                          & (decomposition["update_rate"] == condition["update_rate"])]
        if len(d):
            add("MEASURED", "Growth in CPU cycles per operation relative to 1 thread, split into two parts",
                "cycle_growth = work_growth x stall_growth (an arithmetic identity on the counters). work_growth = instructions per operation "
                "relative to 1 thread. stall_growth = IPC at 1 thread divided by IPC at this thread count. The split is measured; "
                "what causes each part is not.\n" + _csv(d[["algorithm", "threads", "speedup", "cycle_growth", "work_growth", "stall_growth"]]))

    tmax = int(agg["threads"].max())
    upd = agg[(agg["initial_size"] == condition["initial_size"]) & (agg["workload"] == condition["workload"]) & (agg["threads"] == tmax)]
    if upd["update_rate"].nunique() >= 2:
        add("MEASURED", f"Throughput by update rate at {tmax} threads (list size {condition['initial_size']}, {_wl(condition['workload'])})",
            _csv(upd.pivot_table(index="update_rate", columns="algorithm", values="mops").reset_index()))

    for f in findings:
        add("RULE", f"Rule fired: {f['title']} ({f['algorithm']})",
            f"Evidence: {f['evidence']} The tool's stock reading (a hypothesis, not a measurement): {f['likely']}")

    if comparison and comparison.get("matched_configurations"):
        add("MEASURED", "Comparison with the cluster reference dataset (a different machine)",
            f"{comparison['matched_configurations']} configurations exist in both. Median of this run's throughput divided by the cluster's: "
            f"{comparison['median_throughput_ratio']:.2f}. Median rank correlation of algorithm order: {comparison['median_rank_correlation']:.2f}. "
            f"Same fastest algorithm in {comparison['same_best_share_percent']:.0f} % of {comparison['conditions_ranked']} conditions. "
            f"Median difference in speedup (this run minus cluster): {comparison['median_speedup_gap']:.2f}.")

    if model_rows is not None and len(model_rows) and model_meta:
        add("PREDICTED", "Throughput model: predicted speedup for this condition",
            f"Model: {model_meta['model_name']}, trained on {model_meta['n_configurations']} configurations of the cluster reference "
            "(a different machine if the upload is not the cluster data). predicted_speedup is the model's speedup over its own 1-thread "
            "prediction; status says whether the inputs were inside the training data. A gap between measured and predicted speedup "
            "shows this run scales differently from the cluster; it does not show why.\n" + _csv(model_rows))

    if prediction:
        c = prediction["config"]
        lines = [f"Query: {c['algorithm']}, list size {c['initial_size']}, {c['threads']} threads, {_wl(c['workload'])}, {c['update_rate']} % updates.",
                 f"Predicted throughput: {prediction['predicted_mops']:.4g} Mops/s.",
                 f"Conformal interval (nominal 90 %): {prediction['low_mops']:.4g} to {prediction['high_mops']:.4g} Mops/s; "
                 f"measured coverage of this kind of interval on held-out data: "
                 + (f"{prediction['interval_coverage_percent']:.0f} %." if isinstance(prediction.get("interval_coverage_percent"), (int, float))
                    and prediction["interval_coverage_percent"] == prediction["interval_coverage_percent"] else "not testable.")
                 + ("" if prediction.get("interval_calibrated", True) else " This combination of new inputs was not calibrated."),
                 f"Position relative to training data: {prediction['status_text']} ({prediction['status_detail']}).",
                 "Measured value for this exact configuration: " + (f"{prediction['measured_mops']:.4g} Mops/s." if prediction.get("measured_mops") is not None else "none (not measured).")]
        if prediction.get("shap"):
            sh = prediction["shap"]
            lines.append(f"SHAP values (effect on predicted log throughput, shown as factors; baseline = average prediction "
                         f"{sh['baseline_mops']:.4g} Mops/s): " + ", ".join(f"{k} x{v:.3g}" for k, v in sh["factors"].items()) + ".")
            if sh.get("per_feature"):
                props = {k: v for k, v in sh["per_feature"].items() if k.startswith("property:")}
                if props:
                    lines.append("Per-property SHAP values (sampled): " + ", ".join(f"{k[10:]} x{v['factor']:.3g}" for k, v in props.items()) +
                                 ". Properties are fixed per algorithm and overlap with the identity, so this split is how the model "
                                 "assigns credit, not a measured physical effect.")
        add("PREDICTED", "Throughput model: prediction for the configuration selected in the prediction section", "\n".join(lines))

    # Verified algorithm properties for every algorithm in the data or in the question.
    algos = list(dict.fromkeys(list(overview["algorithms"]) + list(focus or [])
                               + ([prediction["config"]["algorithm"]] if prediction else [])))
    for algo in algos:
        p = ap.P.get(algo)
        if p:
            refs = "; ".join(f"{p['file']}:{ln} {what}" for what, ln in p["evidence"])
            add("SOURCE-FACT", f"How {algo} synchronises (verified in {ap.REPO})",
                f"Mechanism: {p['mechanism']}. CAS: {p['cas']}. Locks: {p['locks']}. Validation: {p['validation']}. "
                f"Retry: {p['retry']}. Memory reclamation: {p['reclamation']}. Deletion: {p['deletion']}. Source references: {refs}",
                refs=[(p["file"], ln) for _, ln in p["evidence"]])

    if system:
        add("SYSTEM", "Machine the benchmark ran on", "; ".join(f"{k}: {v}" for k, v in system.items() if not k.startswith("_")))
    for name, text in (source_code or {}).items():
        body, n = number_source(name, text)
        add("USER-SOURCE", f"Uploaded source file {name} ({n} lines; cite as {name}:LINE)", body, file=name, n_lines=n)
    if perf_text:
        kind = perfparse.detect(perf_text)
        if kind == "report":
            rep = perfparse.parse_report(perf_text)
            add("USER-PERF", "Uploaded perf report, parsed (top symbols by sampled overhead)",
                "Category is assigned from the symbol name only and is a hint, not a diagnosis.\n" + _csv(rep, 4)
                + "\nOverhead by category:\n" + _csv(perfparse.summarize_report(rep), 4))
        elif kind == "stat":
            add("USER-PERF", "Uploaded perf stat output, parsed", _csv(perfparse.parse_stat(perf_text), 6))
        else:
            cut = perf_text[:MAX_PERF_CHARS]
            add("USER-PERF", "Uploaded profiler text (format not recognised; raw)" + (" (truncated)" if len(perf_text) > len(cut) else ""), cut)
    return items


def render(items: list[dict]) -> str:
    return "\n\n".join(f"[{i['id']}] ({i['kind']}) {i['title']}\n{i['text']}" for i in items)


def missing(items: list[dict]) -> list[str]:
    """What the model cannot be told because the user has not provided it."""
    kinds = {i["kind"] for i in items}
    titles = " ".join(i["title"] for i in items)
    out = []
    if "Hardware counters for" not in titles:
        out.append("hardware counters (perf stat)")
    if "USER-PERF" not in kinds:
        out.append("function-level profile (perf record / perf report)")
    if "USER-SOURCE" not in kinds:
        out.append("source code of the benchmarked implementation (beyond the verified property summaries)")
    if "SYSTEM" not in kinds:
        out.append("machine description (lscpu)")
    if "PREDICTED" not in kinds:
        out.append("ML prediction")
    return out
