"""Assemble the exportable report. Each part is labelled by where it comes from:
measured results, fixed rules, the trained model, or the language model."""
from __future__ import annotations

import datetime as dt
import html
import re

import pandas as pd

from .loader import WORKLOAD_NAMES


def _table(df: pd.DataFrame, digits: int = 3) -> str:
    if df is None or df.empty:
        return "_none_"
    head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns)
    rows = []
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:.{digits}g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return head + "\n" + "\n".join(rows)


def build_markdown(*, source: str, report: dict, overview: dict, condition_label: str, selection: pd.DataFrame,
                   findings: list[dict], recommendations: pd.DataFrame, comparison: dict | None,
                   prediction: dict | None, model_meta: dict | None, explanation: dict | None) -> str:
    L = ["# Concurrent data structure analysis report", "",
         f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} · Data: {source}", "",
         "How to read this report: **Measured** sections are computed directly from the benchmark files. "
         "**Rule-based findings** come from fixed rules, not from AI. **ML prediction** is the output of a trained model. "
         "**LLM interpretation** is text written by a language model from the evidence above it.", "",
         "## 1. Data (measured)", "",
         f"- Runs used: {report['rows_used']:,} of {report['rows_read']:,} ({report['failed_runs']} failed, "
         f"{report['bad_values']} invalid, {report['duplicates']} duplicate)",
         f"- Configurations: {report['configurations']:,}, runs per configuration {report['min_reps']} to {report['max_reps']}",
         f"- Algorithms: {', '.join(overview['algorithms'])}",
         f"- List sizes: {', '.join(map(str, overview['sizes']))}; threads: {', '.join(map(str, overview['threads']))}",
         f"- Workloads: {', '.join(WORKLOAD_NAMES.get(w, str(w)) for w in overview['workloads'])}; "
         f"update rates (%): {', '.join(map(str, overview['update_rates']))}",
         f"- Median run-to-run variation: {overview['median_cv_percent']:.1f} %",
         f"- Hardware counters: {', '.join(report['counters']) or 'none'}", "",
         f"## 2. Results for {condition_label} (measured)", ""]
    cols = [c for c in ["algorithm", "threads", "mops", "mops_sd", "speedup", "efficiency", "ipc", "cache_misses_per_op"] if c in selection.columns]
    L += [_table(selection.sort_values(["algorithm", "threads"])[cols]), "",
          "mops = mean throughput (million operations per second); speedup is relative to one thread.", ""]
    if comparison and comparison.get("matched_configurations"):
        L += ["## 3. Comparison with the cluster reference (measured)", "",
              f"- Matching configurations: {comparison['matched_configurations']:,}",
              f"- Throughput relative to the cluster (median): {comparison['median_throughput_ratio']:.2f}×",
              f"- Agreement on algorithm ranking (median rank correlation): {comparison['median_rank_correlation']:.2f}",
              f"- Same fastest algorithm: {comparison['same_best_share_percent']:.0f} % of {comparison['conditions_ranked']} conditions", ""]
    L += ["## 4. Rule-based findings (fixed rules, not AI)", ""]
    if findings:
        for f in findings:
            L += [f"- **[{f['severity']}] {f['algorithm']}: {f['title']}.** {f['evidence']} _Stock reading (hypothesis):_ {f['likely']}"]
    else:
        L += ["No rule fired."]
    L += ["", "### Fastest algorithm per condition (measured, at the highest thread count)", "", _table(recommendations), ""]

    L += ["## 5. ML prediction (trained model)", ""]
    if prediction and model_meta:
        c = prediction["config"]
        L += [f"- Model: {model_meta['model_name']}, trained on {model_meta['n_configurations']:,} configurations ({model_meta['trained_at']})",
              f"- Query: {c['algorithm']}, list size {c['initial_size']}, {c['threads']} threads, "
              f"{WORKLOAD_NAMES.get(c['workload'], c['workload'])}, {c['update_rate']} % updates",
              f"- **PREDICTED throughput: {prediction['predicted_mops']:.3g} Mops/s**",
              f"- Conformal interval (nominal 90 %): {prediction['low_mops']:.3g} to {prediction['high_mops']:.3g} Mops/s; measured coverage of "
              f"this interval type on held-out data: " + (f"{prediction['interval_coverage_percent']:.0f} %"
                                                           if isinstance(prediction.get('interval_coverage_percent'), (int, float))
                                                           and prediction['interval_coverage_percent'] == prediction['interval_coverage_percent'] else "not available")
              + ("" if prediction.get("interval_calibrated", True) else " (combination of new inputs not calibrated)"),
              f"- Training-data coverage: {prediction['status_text']} ({prediction['status_detail']})"]
        if prediction.get("measured_mops") is not None:
            L += [f"- MEASURED value for this exact configuration in the training data: {prediction['measured_mops']:.3g} Mops/s"]
        factors = (prediction.get("shap") or {}).get("factors") or prediction.get("factors")
        if factors:
            L += ["- SHAP values (factor on predicted throughput): " + ", ".join(f"{k} ×{v:.2f}" for k, v in factors.items())]
        per = (prediction.get("shap") or {}).get("per_feature") or {}
        props = {k[10:]: v["factor"] for k, v in per.items() if k.startswith("property:")}
        if props:
            L += ["- Per-property SHAP values (sampled; credit split among correlated features, not physical effects): "
                  + ", ".join(f"{k} ×{v:.2f}" for k, v in props.items())]
        L += ["", "A prediction is an estimate, not a measurement. The band comes from the model's errors on held-out configurations."]
    else:
        L += ["No prediction was made in this session. Use the ML predictions section, then return here."]
    L += ["", "## 6. LLM interpretation (generated text)", ""]
    if explanation and explanation.get("ok"):
        status = explanation.get("status", "ok")
        L += [f"_Written by {explanation['model']} from the evidence in this report. Automatic validation: **{status.upper()}**. "
              "It may be wrong; check each statement against the cited evidence._", ""]
        if status == "rejected":
            L += ["The explanation failed the citation checks and is not reproduced here.", ""]
            return "\n".join(L) + "\n"
        for w in explanation.get("warnings", []):
            L += [f"> Check: {w}"]
        L += ["", _demote(explanation.get("display_text", explanation["text"]))]
    else:
        L += ["No explanation was generated in this session."]
    return "\n".join(L) + "\n"


def _demote(md: str) -> str:
    """Push the model's headings one level down so they sit under the report's own section."""
    return re.sub(r"^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", md, flags=re.M)


def _inline(t: str) -> str:
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])[_*]([^_*\n]+)[_*](?![\w*])", r"<i>\1</i>", t)
    return t


def to_html(md: str, title: str = "Concurrent data structure analysis report") -> str:
    """Small Markdown-to-HTML converter covering what the report uses: headings, lists, tables, quotes."""
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{min(n, 6)}>{_inline(line[n:].strip())}</h{min(n, 6)}>")
            i += 1
        elif line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            body = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in body[0]) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body[1:]) + "</tbody></table>")
        elif re.match(r"\s*([-*]|\d+\.) ", line):
            tag = "ol" if re.match(r"\s*\d+\. ", line) else "ul"
            out.append(f"<{tag}>")
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.) ", lines[i]):
                out.append("<li>" + _inline(re.sub(r"^\s*([-*]|\d+\.) ", "", lines[i])) + "</li>")
                i += 1
            out.append(f"</{tag}>")
        elif line.startswith(">"):
            out.append(f"<blockquote>{_inline(line.lstrip('> '))}</blockquote>")
            i += 1
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||>|\s*([-*]|\d+\.) )", lines[i]):
                para.append(lines[i].strip())
                i += 1
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;color:#16263F;line-height:1.5}"
           "h1,h2,h3,h4{color:#14305A}h2{border-bottom:1px solid #DCE4EE;padding-bottom:4px;margin-top:32px}"
           "table{border-collapse:collapse;font-size:13px;margin:8px 0}th,td{border:1px solid #DCE4EE;padding:4px 8px;text-align:left}"
           "th{background:#F4F8FB}blockquote{border-left:3px solid #E07B39;margin:8px 0;padding:4px 12px;background:#FFF7F0}"
           "code{background:#F4F8FB;padding:1px 4px;border-radius:3px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(out)}</body></html>"
