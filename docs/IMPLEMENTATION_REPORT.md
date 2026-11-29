# Implementation report

What was implemented in this round, how it was tested, the actual results, and what still needs data,
experiments or permissions. Numbers below come from the files in `models/` and `docs/`; re-running the
commands in the README regenerates them.

## Phase 1 — Audit

Starting point: a Streamlit app (`app.py`, `views/`) over an analysis core (`cds/`), a Ridge + gradient-boosting
throughput model with per-kind error bands, exact Shapley values over the five raw inputs, and an AI (Gemini) explanation
module with basic citation checks.

Gaps found and addressed:

| Area | Before | After |
|---|---|---|
| Algorithm properties | Five hand-written flags, partly unverified | Nine properties verified line by line in the source, with references |
| Model A vs B | Not tested | Same architecture and folds, five feature sets, paired bootstrap, two ablations |
| Intervals | Empirical quantiles, coverage checked for one kind only | Split-conformal with finite-sample correction, measured coverage for every kind |
| SHAP | Over raw inputs, through the full pipeline | Over the deployed model's engineered features, grouped and per property, cross-checked against `shap` |
| AI explanation | Citations checked | Citations, numbers, file:line references, labels, structure; ok / flagged / rejected; cache; perf parsing |
| Hardware | 8 perf events | 20 counters accepted, derived rates, metric status table, extended collection script |
| Backend | Page only | Shared `cds/service.py`, optional FastAPI `api.py` |

Errors corrected in the earlier descriptions: LL_HARRIS_OPT's insert/remove helps unlink marked nodes (its read-only
search does not); LL_OPTIK has no separate mark (a removed node's lock is left held); LL_COUPLING frees nodes
immediately and allocates without ssmem.

## Phase 2 — Algorithmic properties

Files: `cds/algo_properties.py`, `docs/ALGORITHM_PROPERTIES.md`.

Each property was read from `src/algorithms/linkedlist_*.h`, the node headers in `src/aux/`, `include/lock_if.h`,
`include/optik.h`, `external/include/ssmem.h`, the Makefile and `comp_flags.mk` of ASCYLIB-Cpp commit 3735119.
Your Makefile differs from upstream only in platform detection (WSL2 frequency, `-no-pie`); `GC := 1` and the default
TAS lock are the same.

Testing: an automatic check confirmed every cited line range exists and contains the construct it is cited for
(for example `curr->marked = 1` in LL_LAZY's remove, `optik_revert` in LL_OPTIK's remove). Unit tests pin the key
classifications.

Finding that shapes Phase 3: the six algorithms have six distinct property vectors, and [intercept | properties] has
rank 6, so the properties determine the algorithm exactly.

## Phase 3 — Baseline vs extended

Files: `cds/ml/features.py`, `cds/ml/models.py`, `cds/ml/evaluate.py`, `cds/ml/experiments.py`,
`docs/MODEL_COMPARISON.md`, `models/feature_experiment.json`.

Typical error factor on held-out configurations (lower is better):

| Feature set | Random | Unseen threads | Unseen update rate | Unseen size | Unseen workload | Unseen algorithm |
|---|---|---|---|---|---|---|
| A: configuration + identity | 1.070 | 1.121 | 1.082 | 1.511 | 2.747 | 1.710 |
| B: + algorithmic properties | 1.071 | 1.121 | 1.083 | 1.515 | 2.569 | 1.411 |
| C: properties, no identity | 1.070 | 1.121 | 1.084 | 1.504 | 2.564 | 1.219 |
| A with log1p target | 1.136 | 1.259 | 1.184 | 3.425 | 2.304 | 1.924 |

Conclusions:

- For known algorithms, properties give no practical gain. Paired differences in absolute log error are below 0.003
  (under 0.3 %); for unseen threads and update rates the bootstrap intervals include zero.
- For a held-out algorithm, the typical error improves (1.71× to 1.41×), but LL_COUPLING becomes catastrophic
  (2211× instead of 18×): its `search_locks` property occurs in no other algorithm, so the model has never seen it
  vary and cannot know its effect. The mean error therefore gets worse overall.
- The log1p target used in the earlier notebook is worse than log on every scheme except unseen workload.
  Throughput spans 0.001 to 628 Mops/s, and log1p compresses small values, so relative errors on slow
  configurations are poorly controlled. The pipeline keeps log.
- Ablation: list size is by far the most important input (removing it makes errors 6 to 15 times larger), then
  threads, then workload and update rate.

Decision: Model B is deployed. Its selection score (1.225) is within 0.1 % of Model A (1.224), inside the 1 % tie rule
fixed in `cds/ml/train.py` before training, so the preference for the model whose SHAP values can use verified
properties decides. This is a presentation choice, not an accuracy claim.

## Phase 4 — Intervals and SHAP

Files: `cds/ml/conformal.py`, `cds/ml/shapley.py`, `cds/ml/predict.py`, `cds/ml/train.py`.

Split-conformal intervals (nominal 90 %), with the coverage actually achieved on held-out groups:

| Kind of query | Interval factors | Measured coverage |
|---|---|---|
| All input values measured | 0.80× to 1.27× | 90 % |
| New thread count and new update rate together | 0.61× to 2.42× | 90 % |
| Update rate between measured rates | 0.78× to 1.37× | 85 % |
| Thread count between measured counts | 0.64× to 1.86× | 82 % |
| List size outside measured range | 0.20× to 1.76× | 82 % |
| Thread count outside measured range | 0.73× to 1.41× | 78 % |
| Update rate outside measured range | 0.76× to 3.68× | 77 % |
| List size between measured sizes | 0.78× to 2.04× | not testable (one group) |

Intervals are calibrated for queries whose inputs are all measured, and for the joint new-threads-and-update case
(42 groups). For a single new value they under-cover (77 to 85 %), because there are only 2 to 5 held-out groups.
The app shows this number next to every interval rather than claiming 90 %.

SHAP: exact Shapley values over six feature groups of the deployed model, computed on its own engineered features. A
test confirms they match `shap.explainers.Exact` to 1e-16 and that they add up to the prediction. Per-property values
are sampled (48 antithetic permutations) with standard errors. Mean absolute contribution: list size 1.60, algorithm
identity 0.52, threads 0.48, update rate 0.30, algorithmic properties 0.24, workload 0.22 (log scale).

Model artifacts: the previous model is in `models/backup_20261122-052042/`; every future save backs up automatically.

## Phase 5 — AI explanation module (Gemini)

Files: `cds/llm/evidence.py`, `cds/llm/explain.py`, `cds/perfparse.py`, `cds/service.py`, `api.py`.

- Evidence types: MEASURED, RULE, PREDICTED, SOURCE-FACT (with file:line), USER-SOURCE (line-numbered), USER-PERF
  (parsed), SYSTEM. It now includes the prediction, interval, measured coverage, SHAP values and a direct algorithm
  comparison when requested.
- Prompt: every statement must carry MEASURED / PREDICTED / HYPOTHESIS, cite evidence, use no number absent from the
  evidence, distinguish correlation from causation, write "Insufficient data" where needed, and cite file:line for code.
- Validation after the call: unknown citations (marked in the displayed text), ungrounded numbers, invalid file:line
  references, unlabelled statements, missing sections. More than three bad citations or line references, or no
  citations at all, rejects the answer.
- Eight preset questions match the ones in your brief; free questions are also accepted.
- Errors (missing key, bad key, rate limit, overload, connection) become plain messages; the key never appears.
- Identical requests are served from a cache.

Testing: all of the above with a fake client, plus one call to the real SDK with an invalid key. **A real generated
explanation has not been tested**, because no API key was available in this environment.

## Phase 6 — Integration

- B · ML predictions: PREDICTED and MEASURED values labelled separately; interval with measured coverage and kind;
  training-data coverage; grouped SHAP chart; optional per-property SHAP table; SHAP summary over 150
  configurations; candidate comparison; interval table; Model A vs B results.
- C · AI explanation: question presets, algorithm comparison picker, evidence inspection, validation status, cited
  evidence shown under the answer.
- A · Hardware counters: twelve more metrics when present, and a status table (implemented and tested / implemented
  and untested / planned).
- Reference · Algorithms: the verified property table with evidence for each algorithm.
- Collect data: optional extended perf events in the generated script.
- D · Report: interval coverage, SHAP groups and properties, explanation validation status.

## Phase 7 — Tests

`python -m pytest`: 60 tests pass. They cover the property table and its line references; Model A vs B feature
sets; paired comparison; conformal quantiles and coverage; SHAP against the `shap` library; prediction status and
interval kinds; automatic backups; perf parsing; extended counters; the script generator; evidence building;
validation (invented numbers, bad lines, unknown citations, labels); caching; API errors; the REST API; the report;
and a headless run of the whole page. A browser walkthrough of every section showed no errors.

## Still requires data, experiments or permissions

| Item | What is needed |
|---|---|
| Live AI explanations | A Gemini API key in `.env` |
| Hardware counters on the cluster | Run the generated script with perf on PARAM Ananta; check `perf_event_paranoid` |
| Extended PMU metrics | Collector output with ref-cycles, LLC, Top-Down or memory events (the tool accepts them already) |
| Uncore / NUMA / memory controller | Root or `perf_event_paranoid <= 0`; not implemented |
| `perf record` hotspots from the cluster | Real `perf report --stdio` output (parser tested on samples only) |
| Better unseen-size accuracy | Benchmarks at more list sizes (for example 256, 2048, 4096) |
| Generalising to new algorithms | More algorithms (hash tables, skip lists in ASCYLIB) so properties vary across many structures |
| Calibrated intervals for single new values | More distinct values of each input (more held-out groups) |
