# CDS Analyzer: AI-Assisted Performance Characterization of Concurrent Data Structures
A web tool and research framework that benchmarks six concurrent linked lists on the PARAM Ananta cluster, predicts their
throughput with machine learning, and explains bottlenecks from hardware counters, labelling every result as measured,
predicted or hypothesis.

**Status:** ✅ completed (final review, November 2026)\
**Maintainers:** @madhurrra-ma (Madhura Melgiri), @lvnygupta Lavanya Gupta · Mentor: Prof. Ajay Singh\
**Repository:** https://github.com/turing-house-community/cds-analyzer (Turing House) · mirror: https://github.com/madhurrra-ma/cds-analyzer\
**Live demo:** https://cds-analyzer.streamlit.app (Streamlit Community Cloud; AI explanations are limited to 3 per visitor and 40 per day in the public demo)

![Final poster](docs/demos/completion_poster_preview.png)

## Why
Benchmarks tell you *how fast* a concurrent data structure is, but not *why* it slows down when threads, list size or
update rate change. We wanted a tool that turns raw benchmark runs into explanations you can check: what was measured,
what a trained model predicts for configurations nobody ran, and which hardware behaviour (extra work or processor
stalls) is the likely bottleneck.

## Quickstart
```bash
git clone https://github.com/madhurrra-ma/cds-analyzer.git
cd cds-analyzer
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

On Windows, if `pip` or `streamlit` is not recognised, use `py -m pip install -r requirements.txt` and
`py -m streamlit run app.py`.

Optional extras:

```bash
cp .env.example .env          # then paste a Gemini API key after GEMINI_API_KEY= (only section C needs it)
pip install -r requirements-api.txt && uvicorn api:app --port 8000   # REST API, docs at http://localhost:8000/docs
pip install -r requirements-dev.txt && python -m pytest tests   # test suite (several minutes)
```

## What the web tool does
Upload one or more benchmark CSV files (or use the bundled data) and pick a condition in the sidebar
(list size, workload, update rate). The page has five sections:

| Section | What you get | Where the numbers come from |
|---|---|---|
| **A · Benchmark analysis** | Overview and validation report, throughput and speedup vs. threads, update-rate and workload sensitivity, hardware-counter charts, comparison with the cluster reference, rule-based findings, fastest algorithm per condition, downloadable summary table | **Measured**, fixed formulas and rules, no AI |
| **B · ML predictions** | Throughput for any configuration (even unmeasured), a 90 % conformal interval with its *measured* coverage, a note on how far the query is from the training data, SHAP values by input and by algorithm property; optionally retrain the model on your own upload | **Predicted** by the trained model |
| **C · AI explanation** | Six-section explanation (performance, bottlenecks, algorithms, hardware, optimizations, evidence and confidence) written by Google Gemini from numbered evidence, with 8 preset questions or your own; every answer is validated and marked ok / flagged / rejected | **LLM interpretation**, checked against the evidence |
| **D · Report** | Everything above in one HTML or Markdown document, each part labelled by origin | Mixed, labelled |
| **Reference** | Algorithm properties verified line by line in the ASCYLIB-Cpp source, the machines behind the data (paste your own `lscpu`), benchmark and `perf` commands, the collection scripts, and a **script generator** for any Linux machine | Documentation |

### Screenshots (live app, bundled PARAM Ananta data)

| | |
|---|---|
| ![Overview](docs/demos/completion_app_1_overview.jpg) **A · Overview:** validation report and dataset summary | ![Scalability](docs/demos/completion_app_2_scalability.jpg) **A · Scalability:** throughput and speedup vs. threads |
| ![Hardware counters](docs/demos/completion_app_3_hardware_counters.jpg) **A · Hardware counters:** LLC misses, IPC, cycles per operation | ![Findings](docs/demos/completion_app_4_findings.jpg) **A · Findings:** rule-based bottleneck indicators with evidence |
| ![ML prediction](docs/demos/completion_app_5_ml_prediction.jpg) **B · ML prediction:** prediction, conformal interval, measured coverage, SHAP | ![AI explanation](docs/demos/completion_app_6_ai_explanation.jpg) **C · AI explanation:** Gemini's answer with MEASURED / HYPOTHESIS labels, evidence citations and the automatic validation result |
| ![Report](docs/demos/completion_app_7_report.jpg) **D · Report:** one document, every part labelled by origin | ![Reference](docs/demos/completion_app_8_reference.jpg) **Reference:** algorithm properties verified in the ASCYLIB-Cpp source |

Highlights:

- **Many CSV layouts accepted:** cluster and laptop formats, column aliases (`list_size`, `throughput_mops`, …), and the
  grouped `perf` format (`measurement_group`, `event_1/2`, `counter_1/2`). Failed runs, duplicates and non-positive
  values are reported and left out; summary or pivot tables are skipped with a message.
- **Hardware-counter analysis:** IPC, cycles/op, instructions/op, LLC references, misses and miss rate, branch misses,
  and a **scaling decomposition** that splits the growth of cycles per operation into extra instructions (spinning,
  retries) and higher cycles per instruction (stalls).
- **Rule-based findings:** non-scaling, throughput collapse with updates, peak-then-drop, cache misses growing with
  threads, IPC drops, noisy measurements. Each finding shows its evidence and how the algorithm synchronises.
- **Honest ML:** model chosen on grouped hold-out (unseen list size, thread count, update rate), not random splits;
  intervals report the coverage actually achieved; predictions are refused for algorithms or workloads not in training.
- **Evidence-checked AI:** citations, numbers and `file:line` references in the answer must exist in the evidence;
  every statement needs a MEASURED / PREDICTED / HYPOTHESIS label. Optional source-code and `perf report` uploads are
  passed with line numbers. Only the evidence shown in the page is sent; the raw CSV and the key never leave the server.
- **REST API:** `GET /api/health`, `POST /api/predict`, `POST /api/explain` (with `"dry_run": true` it returns the
  evidence without calling Gemini), `GET /api/hardware`, `GET /api/datasets/cluster_hw/validation`.

## Where we are
**Works today**

- Benchmarks of six ASCYLIB-Cpp linked lists (LL_LAZY, LL_OPTIK, LL_PUGH, LL_HARRIS_OPT, LL_OPTIK_GL, LL_COUPLING) on
  PARAM Ananta: 1,512 configurations (threads 1–32, sizes 64/1024/8192, uniform/skewed workloads, 0–100 % updates).
- Bundled datasets: **13,608 hardware-counter runs** (cycles, instructions, LLC references/misses, branches/misses;
  no counter multiplexing), **4,536 throughput runs**, and a laptop dataset of 1,260 runs with `perf` counters.
- Throughput model (Ridge + gradient boosting, Model B with 9 verified algorithm properties). Typical error factor:
  **1.07×** random 5-fold, **1.51×** unseen list size (the mid-review Random Forest: 10.75×), **1.12×** unseen thread
  count, **1.08×** unseen update rate.
- Main measured findings (size 1024, 10 % updates, 32 threads): the four scalable lists reach 13.0–13.9× speedup and
  their extra cycles per operation are pure stalls (no extra instructions); LL_OPTIK_GL executes 2.45× more
  instructions per operation (consistent with spinning on its global lock) and LL_COUPLING's cycles per instruction
  grow 17.9×.

**Known issues**

- The saved model must be loaded with the pandas and scikit-learn versions pinned in `requirements.txt`. With other
  versions the app retrains from `data/reference_cluster.csv` at start-up (several minutes) instead of failing.
- The exact job scripts behind the grouped hardware-counter files and the LL_COUPLING recovery job (7848) are not in
  this repository. `scripts/cluster/run_perf_experiment.sh` is the closest template (same benchmark and `perf` events,
  one row per run instead of three event groups).

**Next:** hash tables and skip lists, more list sizes, `perf record` hotspots, NUMA/uncore counters. Details and owners
are in [PLAN.md](PLAN.md); the history is in [LOG.md](LOG.md).

## How to join
1. Read this README, then skim [LOG.md](LOG.md) to see how we got here.
2. Pick a task marked 🙋 in [PLAN.md](PLAN.md) (or ask a maintainer).
3. Ping us on GitHub issues in this repository, or reach the maintainers through the Turing House community.

## Resources
- Final poster: [docs/talks/completion_poster.pdf](docs/talks/completion_poster.pdf) · mid-review poster:
  [docs/talks/midpoint_poster.pdf](docs/talks/midpoint_poster.pdf)
- Project docs: [docs/README.md](docs/README.md) (dataset, data quality, algorithm properties, model comparison,
  implementation report)
- ASCYLIB-Cpp benchmark suite and papers:
  - T. David, R. Guerraoui, V. Trigonakis. *Asynchronized Concurrency: The Secret to Scaling Concurrent Search Data Structures.* ASPLOS 2015.
  - R. Guerraoui, V. Trigonakis. *Optimistic Concurrency with OPTIK.* PPoPP 2016.
  - T. L. Harris. *A Pragmatic Implementation of Non-Blocking Linked-Lists.* DISC 2001.
  - S. Heller et al. *A Lazy Concurrent List-Based Set Algorithm.* OPODIS 2005.
  - S. M. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.

---

## Reference

### Input format
Raw per-run CSV files, one row per benchmark run. Several files can be uploaded together.

Required columns: `algorithm`, `threads`, `initial_size` (or `list_size`), `workload`, `update_rate`,
`mops` (or `throughput_mops`). Optional: `rep` (or `run`), `exit_code`, `duration_ms`, and `perf stat` counters
(`cycles`, `instructions`, `cache_references`, `cache_misses`, `branches`, `branch_misses`, `context_switches`,
`cpu_migrations`, plus extended events such as `ref_cycles`, `page_faults`, `l1d_loads`, `llc_loads`).
Workload codes: 0 = uniform, 2 = skewed.

### The throughput model
- Saved model: `models/throughput_model.joblib`; evaluation: `models/throughput_model.EVALUATION.md`; plots:
  `models/throughput_model_plots/`.
- Architecture: Ridge regression on log(throughput) with interaction terms learns the trend; gradient boosting learns
  its residuals. Model B adds nine binary algorithmic properties to the configuration and algorithm identity.
- Intervals: split-conformal, nominal 90 %, one interval per kind of query (all inputs measured, new thread count,
  new update rate, new list size, new thread count and update rate together), with the coverage achieved on held-out groups.

```bash
python -m cds.ml.train                                              # retrain, comparing all candidate models
python -m cds.ml.train --data data/reference_cluster.csv my_runs.csv  # retrain with new benchmark data added
python -m cds.ml.experiments                                        # baseline vs. extended (algorithm properties)
```

```python
import pandas as pd
from cds.ml import predict

model = predict.load()
query = pd.DataFrame([dict(algorithm="LL_LAZY", initial_size=2048, threads=16, workload=0, update_rate=10)])
print(predict.predict(model, query))                                  # prediction, interval, coverage, data status
print(predict.explain(model, query.iloc[0].to_dict(), detail=True))   # SHAP by group and by property
```

### The AI explanation (Google Gemini)
1. Create a key at https://aistudio.google.com ("Get API key" → "Create API key").
2. Copy `.env.example` to `.env` next to `app.py` and put the key after `GEMINI_API_KEY=`.
3. Restart the app. `CDS_LLM_MODEL` selects the model (default `gemini-3.5-flash-lite`). If the chosen model is busy, too slow or retired,
   the app answers with `gemini-3.5-flash-lite` instead and says so above the answer. Each request stops after 90 seconds.

The key is read by the Python process only; it is never shown on the page, returned by the API or written to reports.
On Streamlit Community Cloud, put the key in the app's **Settings → Secrets** as `GEMINI_API_KEY = "..."` instead of a `.env` file.

**Limits** (so a public deployment cannot use up the key's quota): on Streamlit Cloud each visitor can generate 3
explanations and the whole app 40 per day; reused (cached) answers do not count. Change them with
`CDS_AI_SESSION_LIMIT` and `CDS_AI_DAILY_LIMIT` (0 switches a limit off). Running on your own computer has no limit.
Without a key the rest of the app works normally. Identical requests are answered from a cache.

### PARAM Ananta hardware-counter dataset
Raw files: `data/cluster_hw/raw/` (never modified). Final dataset and ML-ready table: `data/processed/`.
Rebuild and validate with `python -m cds.hwdata`. Details: [docs/HW_DATASET.md](docs/HW_DATASET.md) and
[docs/HARDWARE_DATA_QUALITY.md](docs/HARDWARE_DATA_QUALITY.md).

### Repository layout
- `app.py` – the Streamlit page: sidebar, section A and Reference; `views/` – sections B, C and D.
- `cds/` – analysis core: `loader`, `analysis`, `compare`, `rules`, `charts`, `catalog`, `scriptgen`, `report`,
  `algo_properties` (verified source properties), `hwdata` (cluster dataset), `perfparse`, `service` (shared backend).
- `cds/ml/` – features, candidate models, validation, conformal intervals, training, experiments, prediction, SHAP.
- `cds/llm/` – settings, evidence pack, prompt, Gemini call, answer validation and cache.
- `api.py` – optional FastAPI backend.
- `data/` – bundled datasets; `models/` – saved model and evaluation; `scripts/` – data-collection scripts.
- `docs/` – documentation, posters (`docs/talks/`) and demos (`docs/demos/`).
- `tests/` – pytest suite; one test contacts the Gemini API with an invalid key.
- `project.yml`, `PLAN.md`, `LOG.md` – Turing House project files.

### Not built, or needs data or permissions
- Extended PMU metrics (ref-cycles, Top-Down, memory loads/stores): accepted and analysed, but untested on real data.
- Uncore / memory-controller / NUMA counters: not implemented; usually need root access on the cluster.
- Static analysis of source code: none. Uploaded code goes to Gemini with line numbers, and its line references are checked.
- A bottleneck classifier: not trained; there is no labelled bottleneck data.

