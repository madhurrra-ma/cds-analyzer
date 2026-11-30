# Project Log: CDS Analyzer
Newest entries at the top. One or two lines each: what was tried, what worked, what broke, and why decisions were made.
Tag event entries with [LAUNCH], [MIDPOINT], or [COMPLETION].

## 2026-11-30
- AI explanations switched on in the live demo (key stored in Streamlit Secrets). Limits added so the key's quota cannot
  be used up: 3 explanations per visitor and 40 per day; cached answers and failed requests do not count.
- gemini-3.8-flash and 3.7-flash returned 504/503 (overloaded) and the old default model name no longer existed. Default
  changed to gemini-3.5-flash-lite (about 4 s per explanation); a busy model now falls back to it automatically, and every
  request stops after 90 seconds instead of spinning forever.
- On Streamlit Cloud the AI section explains how to add the key as a secret instead of reporting a missing .env file.
- Repository re-created under the same name so the GitHub contributor list shows only the maintainers.

## 2026-11-29
- [COMPLETION] Final poster updated with hardware-counter results, the new model and the web tool
  (`docs/talks/completion_poster.pdf`). Repository published and reorganised in the Turing House format.
- AI explanation now uses Google Gemini only; the second provider was removed to keep one supported setup.
- Found that the saved model cannot be loaded with older pandas versions; the app falls back to retraining at start-up.
  Pinning versions is on PLAN.md.
- Checked which cluster scripts are in the repo: `run_full_experiment.sh` matches the throughput dataset; the original
  grouped-`perf` job script and the LL_COUPLING recovery job are not available, so `run_perf_experiment.sh` is kept as the template.
- Retrained the model with the installed packages and pinned versions in `requirements.txt` so the saved model loads
  everywhere; test-only packages moved to `requirements-dev.txt`. Deployed the web tool on Streamlit Community Cloud.

## 2026-11-22
- Model retrained and saved: Ridge + gradient boosting, Model B (identity + 9 verified algorithm properties), chosen on
  grouped hold-out. Typical error for an unseen list size 1.51× (Random Forest: 10.75×).
- Algorithm properties improve a held-out algorithm (1.71× → 1.41×) but give no practical gain for known ones; the app
  therefore predicts only for algorithms in the training data (`docs/MODEL_COMPARISON.md`).

## Earlier (dates not recorded)
- Hardware counters collected on PARAM Ananta with `perf stat` in three event groups (cpu, cache, branch) so no counter is
  multiplexed. LL_COUPLING job 7789 collapsed at ≥ 2 threads (931 runs at 0 Mops/s, clock ≈ 2 GHz); recovery job 7848,
  built with `-DNO_SET_CPU`, reproduced the reference throughput and replaced it. Raw files kept unchanged.
- Tested hardware counters as model inputs on the laptop data: error changed by 2 % and counters do not exist for an
  unmeasured configuration, so they are used for diagnosis, not prediction.
- [MIDPOINT] Mid-review poster: Random Forest with log1p target, R² = 0.993 on a random split but negative R² for unseen
  list sizes, which became the main open problem (`docs/talks/midpoint_poster.pdf`).
- Throughput dataset: 4,536 runs (1,512 configurations × 3 repetitions) on PARAM Ananta with
  `scripts/cluster/run_full_experiment.sh`; laptop prototype runs with `perf` counters (`scripts/laptop/`).
- [LAUNCH] Project started with Prof. Ajay Singh: AI-assisted performance characterization of concurrent data structures.
