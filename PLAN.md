# Execution Plan: CDS Analyzer
_Last updated: 2026-11-29 by @madhurrra-ma_

## Goal
A web tool that turns concurrent-data-structure benchmark runs into measured analysis, honest throughput predictions
and evidence-checked explanations of bottlenecks, demonstrated on six ASCYLIB-Cpp linked lists on PARAM Ananta.

## Phase 1: Launch → Midpoint
- [x] Benchmark six linked lists on PARAM Ananta: 1,512 configurations × 3 repetitions (throughput) — @madhurrra-ma, Lavanya Gupta
- [x] Clean, validated dataset and statistical aggregation
- [x] First ML model (Random Forest) and SHAP analysis
- [x] Mid-review poster (`docs/talks/midpoint_poster.pdf`)

## Phase 2: Midpoint → Completion
- [x] Collect hardware counters on the cluster with `perf stat` (13,608 runs, three event groups, no multiplexing)
- [x] Find and fix the LL_COUPLING anomaly (job 7789 replaced by recovery job 7848)
- [x] Fix generalisation to unseen list sizes: Ridge + gradient boosting, Model B (typical error 10.75× → 1.51×)
- [x] Split-conformal intervals with measured coverage; exact SHAP values
- [x] Verify algorithm properties line by line in the ASCYLIB-Cpp source
- [x] Hardware-counter analysis and scaling decomposition (extra work vs. stalls)
- [x] Streamlit web tool (sections A–D), REST API, report export, collection-script generator
- [x] Evidence-checked AI explanation with Google Gemini
- [x] Final poster (`docs/talks/completion_poster.pdf`) and repository in Turing House format

## Housekeeping (small, good first tasks)
- [ ] Retrain and save the model with the current pandas / scikit-learn, and pin versions in `requirements.txt` — unassigned 🙋
- [ ] Copy the grouped-perf job script and the LL_COUPLING recovery script (job 7848) from the cluster into `scripts/cluster/` — @madhurrra-ma
- [ ] Add the ASCYLIB-Cpp build commands (including `-DNO_SET_CPU`) to `docs/` — unassigned 🙋
- [ ] Add screenshots of each app section to `docs/demos/` — unassigned 🙋
- [ ] Make the app tests independent of model retraining time (`tests/test_app.py`) — unassigned 🙋

## Stretch / Ideas
- Benchmark hash tables and skip lists from ASCYLIB, so algorithm properties vary across structures
- More list sizes (256, 2048, 4096) to tighten unseen-size intervals
- `perf record` hotspots from the cluster, and NUMA / uncore counters (needs `perf_event_paranoid` ≤ 0)
- Predict hardware counters (IPC, misses per operation) as targets; cluster configurations into regimes
- A bottleneck classifier once labelled data exists
- Run the benchmarks on a second architecture (AMD or ARM)

## Blockers & Open Questions
- Uncore and NUMA counters need elevated permissions on PARAM Ananta (ask the cluster admins).
- Why LLC misses per operation appear only at 24+ threads: thread placement across sockets was not recorded. A rerun
  with placement logged would settle it.

<!--
Conventions:
- Tick boxes as tasks finish; add a line to LOG.md if anything was learned.
- Mark unassigned tasks with 🙋 so newcomers can pick them up.
- Update "Last updated" whenever you edit this file.
-->
