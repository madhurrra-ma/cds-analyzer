"""Shared backend logic used by both the Streamlit page and the REST API (api.py).

No Streamlit or web-framework code here, so the same functions can be called from anywhere.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from . import analysis, compare, loader, rules
from .llm import evidence
from .ml import predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUNDLED = {"sample": "sample_laptop_perf.csv", "reference": "reference_cluster.csv",
           "cluster_hw": "processed/cluster_hw_measurements.csv"}


def load_data(source: str | None = "cluster_hw", files: list[tuple[str, bytes]] | None = None, duration_ms: float = 4000.0) -> dict:
    """Load uploaded files (name, bytes) or a bundled dataset. Raises loader.BadCSV with a readable message."""
    if files:
        df, report = loader.load([(n, io.BytesIO(b)) for n, b in files])
        name = ", ".join(n for n, _ in files)
    else:
        if source not in BUNDLED:
            raise loader.BadCSV(f"Unknown bundled dataset '{source}'. Use one of: {', '.join(BUNDLED)}.")
        if source == "cluster_hw" and not (DATA / BUNDLED[source]).exists():
            from . import hwdata
            hwdata.write()
        df, report = loader.load([(Path(BUNDLED[source]).name, DATA / BUNDLED[source])])
        name = f"bundled {source} dataset"
    agg = analysis.aggregate(df, duration_ms)
    return {"df": df, "report": report, "agg": agg, "overview": analysis.overview(df, agg), "name": name,
            "is_reference": (not files) and source == "reference"}


def reference_agg() -> pd.DataFrame:
    df, _ = loader.load([(BUNDLED["reference"], DATA / BUNDLED["reference"])])
    return analysis.aggregate(df)


def prediction_record(art: dict, config: dict, detail: bool = True) -> dict:
    """Prediction, interval, coverage and SHAP values for one configuration, as plain data."""
    row = predict.predict(art, pd.DataFrame([config])).iloc[0]
    rec = {"config": config, "predicted_mops": float(row["predicted_mops"]), "low_mops": float(row["low_mops"]),
           "high_mops": float(row["high_mops"]), "status": row["status"], "status_text": predict.STATUS_TEXT[row["status"]],
           "status_detail": row["status_detail"], "interval_kind": row["interval_kind"],
           "interval_coverage_percent": float(row["interval_coverage_percent"]), "interval_calibrated": bool(row["interval_calibrated"]),
           "measured_mops": predict.measured(art, config), "model_name": art["meta"]["model_name"],
           "model_trained_at": art["meta"]["trained_at"]}
    if row["status"] != "unsupported":
        rec["shap"] = predict.explain(art, config, detail=detail)
    return rec


def evidence_for(data: dict, ref: pd.DataFrame, condition: dict, *, art: dict | None = None, include_model: bool = True,
                 prediction: dict | None = None, focus: list | None = None, system: dict | None = None,
                 source_code: dict | None = None, perf_text: str | None = None, findings: list | None = None) -> list[dict]:
    agg = data["agg"]
    comparison = None
    if not data["is_reference"]:
        m = compare.matched(agg, ref)
        comparison = compare.summary(m, compare.ranking_agreement(m))
    model_rows = model_meta = None
    if include_model and art is not None:
        sel = agg[(agg["initial_size"] == condition["initial_size"]) & (agg["workload"] == condition["workload"])
                  & (agg["update_rate"] == condition["update_rate"])].dropna(subset=["speedup"])
        if len(sel):
            model_rows, model_meta = predict.speedup_table(art, sel), art["meta"]
    return evidence.build(report=data["report"], overview=data["overview"], agg=agg, condition=condition,
                          findings=findings if findings is not None else rules.findings(agg), comparison=comparison,
                          decomposition=analysis.scaling_decomposition(agg), model_rows=model_rows, model_meta=model_meta,
                          prediction=prediction if include_model else None, focus=focus, system=system,
                          source_code=source_code or None, perf_text=perf_text)
