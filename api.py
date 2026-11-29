"""Optional REST backend exposing the same analysis, prediction and explanation functions as the page.

Run:   uvicorn api:app --port 8000          (docs at http://localhost:8000/docs)
Needs: pip install -r requirements-api.txt

The Gemini API key is read from the server's environment or .env and is never returned by any endpoint.
"""
from __future__ import annotations

import base64
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from cds import loader, service
from cds.llm import config as llm_config
from cds.llm import explain as llm
from cds.ml import predict

app = FastAPI(title="Concurrent Data Structure Analyzer API", version="1.0")


def _clean(o):
    """JSON-safe copy: NaN and infinities become null, numpy scalars become Python numbers."""
    import math

    import numpy as np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


@lru_cache(maxsize=1)
def _model() -> dict:
    return predict.load()


@lru_cache(maxsize=1)
def _ref():
    return service.reference_agg()


class Config(BaseModel):
    algorithm: str
    initial_size: int = Field(gt=0)
    threads: int = Field(gt=0)
    workload: int = 0
    update_rate: int = Field(ge=0, le=100)


class PredictRequest(Config):
    explain: bool = True


class Condition(BaseModel):
    initial_size: int
    workload: int = 0
    update_rate: int


class UploadedFile(BaseModel):
    name: str
    content_base64: str


class ExplainRequest(BaseModel):
    data: str = Field("cluster_hw", description="bundled dataset: 'cluster_hw' (default, hardware counters); ignored when csv_files is given")
    csv_files: list[UploadedFile] = []
    condition: Condition
    focus: list[str] = []
    question: str | None = None
    prediction: Config | None = None
    include_model: bool = True
    source_code: dict[str, str] = {}
    perf_text: str | None = None
    dry_run: bool = Field(False, description="return the evidence without calling the language model")


@app.get("/api/health")
def health():
    s = llm_config.settings()
    try:
        meta = _model()["meta"]
        model = {"name": meta["model_name"], "trained_at": meta["trained_at"], "n_configurations": meta["n_configurations"]}
    except predict.ModelUnavailable as e:
        model = {"error": str(e)}
    return {"model": model, "llm_configured": s["configured"], "llm_provider": s["provider"], "llm_model": s["model"]}


@app.post("/api/predict")
def predict_endpoint(req: PredictRequest):
    art = _model()
    rec = service.prediction_record(art, req.model_dump(exclude={"explain"}), detail=req.explain)
    if rec["status"] == "unsupported":
        raise HTTPException(422, f"Not predictable: algorithm must be one of {art['meta']['grid']['algorithm']} "
                                 f"and workload one of {art['meta']['grid']['workload']}.")
    if not req.explain:
        rec.pop("shap", None)
    rec["label"] = "PREDICTED (ML model output, not a measurement)"
    return _clean(rec)


@app.post("/api/explain")
def explain_endpoint(req: ExplainRequest):
    try:
        files = [(f.name, base64.b64decode(f.content_base64)) for f in req.csv_files]
        data = service.load_data(req.data, files or None)
    except (loader.BadCSV, ValueError) as e:
        raise HTTPException(422, str(e))
    cond = req.condition.model_dump()
    sel = data["agg"][(data["agg"]["initial_size"] == cond["initial_size"]) & (data["agg"]["workload"] == cond["workload"])
                      & (data["agg"]["update_rate"] == cond["update_rate"])]
    if sel.empty:
        raise HTTPException(422, "No measured runs for that condition in the selected data.")
    art = _model()
    pred = service.prediction_record(art, req.prediction.model_dump()) if req.prediction else None
    items = service.evidence_for(data, _ref(), cond, art=art, include_model=req.include_model, prediction=pred,
                                 focus=req.focus, source_code=req.source_code, perf_text=req.perf_text)
    if req.dry_run:
        return _clean({"evidence": items, "prompt_chars": len(llm.user_prompt(items, req.question))})
    result = llm.explain(items, req.question)
    if not result["ok"]:
        code = {"not_configured": 503, "rate_limit": 429, "auth": 502, "connection": 502, "overloaded": 503}.get(result["kind"], 502)
        raise HTTPException(code, result["message"])
    return _clean({"explanation": result, "evidence": items, "label": "LLM-generated interpretation of the evidence"})


@app.get("/api/hardware")
def hardware_endpoint():
    """Cluster hardware description (lscpu per node) and per-algorithm run metadata."""
    from cds import hwdata
    return _clean(hwdata.hardware())


@app.get("/api/datasets/cluster_hw/validation")
def cluster_hw_validation():
    """How the final hardware dataset was built (replacements) and the result of every validation check."""
    from cds import hwdata
    d, log = hwdata.build()
    return _clean({"records": int(len(d)), "per_algorithm": d.groupby("algorithm").size().to_dict(), "build": log,
                   "validation": hwdata.validate(d, hwdata.manifest()["expected"])})
