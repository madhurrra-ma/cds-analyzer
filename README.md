# Concurrent Data Structure Analyzer

Upload ASCYLIB-Cpp benchmark CSV files and get:

- **A · Benchmark analysis** – validation, graphs, statistics, algorithm comparison, hardware-counter analysis,
  comparison with the Param Ananta cluster reference, and rule-based findings. Fixed formulas and rules; no AI.
- **B · ML predictions** – Ridge regression + gradient boosting (Model B, with verified algorithmic properties) predicts
  throughput, with a split-conformal interval, its *measured* coverage, a training-data coverage check, and exact SHAP values.
- **C · AI explanation** – Claude (Anthropic API) reads numbered evidence the tool computed and writes an explanation
  labelled MEASURED / PREDICTED / HYPOTHESIS. The backend validates every citation, number and file:line reference and
  flags or rejects the answer. Optional; needs an API key.
- **D · Report** – everything above in one document (HTML or Markdown), each part labelled by where it comes from.
- **Bundled data** – "PARAM Ananta cluster" (hardware counters, all six algorithms, 13,608 runs; LL_COUPLING from recovery
  job 7848) and "Laptop" (perf counters, 1,260 runs). Or upload your own CSV.
- **Reference** – algorithm properties verified in the source (with file:line evidence), machines, commands, scripts.
- **REST API (optional)** – `api.py` exposes prediction and explanation endpoints for other front ends.

## Run

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

On Windows, if `pip` or `streamlit` is not recognised, use `py -m pip install -r requirements.txt` and
`py -m streamlit run app.py`.

## Input

Raw per-run CSV files, one row per benchmark run. Several files can be uploaded together.

Required columns: `algorithm`, `threads`, `initial_size` (or `list_size`), `workload`, `update_rate`,
`mops` (or `throughput_mops`). Optional: `rep` (or `run`), `exit_code`, `duration_ms`, and `perf stat` counters
(`cycles`, `instructions`, `cache_references`, `cache_misses`, `branches`, `branch_misses`, `context_switches`,
`cpu_migrations`). Workload codes: 0 = uniform, 2 = skewed. Summary or pivot tables are skipped with a message.

## The throughput model

- Saved model: `models/throughput_model.joblib` (previous versions are copied to `models/backup_<date>/` before every save)
- Evaluation: `models/throughput_model.EVALUATION.md`, plots in `models/throughput_model_plots/`
- Baseline vs extended experiment: `docs/MODEL_COMPARISON.md` (`python -m cds.ml.experiments`)
- Algorithm properties with source references: `docs/ALGORITHM_PROPERTIES.md`
- Architecture: Ridge regression on log(throughput) with interaction terms learns the trend; gradient boosting learns
  its residuals. Model B adds nine binary algorithmic properties to the configuration and algorithm identity.
- Intervals: split-conformal, nominal 90 %, one interval per kind of query (all inputs measured, new thread count,
  new update rate, new list size, new thread count and update rate together). The coverage actually achieved on
  held-out groups is reported next to each interval.

Retrain, comparing all candidate models (about two minutes):

```bash
python -m cds.ml.train
```

Retrain with new benchmark data added:

```bash
python -m cds.ml.train --data data/reference_cluster.csv my_new_runs.csv
```

Re-run the baseline-versus-extended experiment (about four minutes):

```bash
python -m cds.ml.experiments
```

Use it from Python:

```python
import pandas as pd
from cds.ml import predict

model = predict.load()
query = pd.DataFrame([dict(algorithm="LL_LAZY", initial_size=2048, threads=16, workload=0, update_rate=10)])
print(predict.predict(model, query))                          # prediction, interval, coverage, training-data status
print(predict.explain(model, query.iloc[0].to_dict(), detail=True))   # SHAP by group and by property
```

## The AI explanation (optional): Google Gemini or Claude

1. Create a Gemini key at https://aistudio.google.com ("Get API key" → "Create API key").
2. Copy `.env.example` to `.env` in this folder and put the key after `GEMINI_API_KEY=`.
3. Restart the app.

For Claude instead, set `ANTHROPIC_API_KEY=` and leave the Gemini line empty. `CDS_LLM_PROVIDER` forces one provider
when both keys are present; `CDS_LLM_MODEL` selects the model (Gemini default: `gemini-flash-latest`).

The key is read by the Python process only; it is never shown on the page, returned by the API or written to reports.
Without a key the section explains how to enable it and the rest of the app works normally. Identical requests are
answered from a cache.

Validation applied to every answer (same for both providers): citations must exist in the evidence; numbers must
appear in the evidence; file:line references must point to an uploaded file and an existing line, or to a range in the
verified property table; statements must carry a MEASURED / PREDICTED / HYPOTHESIS label; all six sections must be
present. Outcome: ok, flagged, or rejected.

What is sent to the provider: only the evidence listed in the section's "Inspect the evidence" panel. The raw CSV is not sent.

## REST API (optional)

```bash
pip install -r requirements-api.txt
```

```bash
uvicorn api:app --port 8000
```

Endpoints (interactive docs at http://localhost:8000/docs): `GET /api/health`, `POST /api/predict`,
`POST /api/explain` (with `"dry_run": true` it returns the evidence without calling Claude).

## PARAM Ananta hardware-counter dataset

Raw files: `data/cluster_hw/raw/` (never modified). Final dataset and ML-ready table: `data/processed/`.
Rebuild and validate with:

```bash
python -m cds.hwdata
```

Details, replacement rule and schema: `docs/HW_DATASET.md`. Data quality: `docs/HARDWARE_DATA_QUALITY.md`.
API: `GET /api/hardware`, `GET /api/datasets/cluster_hw/validation`; `POST /api/explain` accepts `"data": "cluster_hw"`.

## Layout

- `app.py` – the page: sidebar, section A and Reference.
- `views/` – sections B, C and D.
- `cds/loader.py`, `analysis.py`, `compare.py`, `rules.py`, `charts.py`, `catalog.py`, `scriptgen.py`, `report.py` – analysis core.
- `cds/algo_properties.py` – algorithm properties verified in the ASCYLIB-Cpp source, with line references.
- `cds/hwdata.py` – builds and validates the PARAM Ananta hardware dataset, hardware description, ML-ready table.
- `cds/perfparse.py` – parser for `perf report --stdio` and `perf stat` text.
- `cds/service.py` – shared backend functions used by the page and the API.
- `cds/ml/` – features, candidate models, validation, conformal intervals, training, experiments, prediction, SHAP.
- `cds/llm/` – settings, evidence pack, prompt, API call, answer validation and cache.
- `api.py` – optional FastAPI backend.
- `docs/` – algorithm properties, model comparison, implementation report.
- `data/` – cluster reference (4,536 runs) and a laptop sample with `perf stat` counters (1,260 runs).
- `models/` – saved model and its evaluation.
- `scripts/` – the scripts that produced the bundled data.
- `tests/` – `python -m pytest` (77 tests, about three minutes; one contacts the Anthropic API with an invalid key).

## Not built, or needs data or permissions

See `docs/IMPLEMENTATION_REPORT.md` for the full list. In short:

- Extended PMU metrics (ref-cycles, LLC, Top-Down, memory loads/stores): accepted and analysed, but untested on real data.
- Uncore / memory-controller / NUMA counters: not implemented; usually need root access on the cluster.
- Static analysis of source code: none. Uploaded code goes to Claude with line numbers, and its line references are checked.
- A bottleneck classifier: not trained; there is no labelled bottleneck data.
