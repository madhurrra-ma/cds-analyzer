# Docs
Everything that helps people understand and learn from this project.

- Tutorials, notes, design explanations, paper summaries: `.md` files in this folder, listed below.
- `talks/`: posters from each review. `talks/poster_source/` has the HTML, figures and figure script of the final poster.
- `demos/`: what shows the project at each phase (named `launch.*`, `midpoint.*`, `completion.*`).

## Index
- [HW_DATASET.md](HW_DATASET.md) — how the PARAM Ananta hardware-counter dataset is built, its schema and the LL_COUPLING replacement rule
- [HARDWARE_DATA_QUALITY.md](HARDWARE_DATA_QUALITY.md) — validation checks, repeatability, the LL_COUPLING anomaly and how to interpret the counters
- [ALGORITHM_PROPERTIES.md](ALGORITHM_PROPERTIES.md) — algorithm properties verified line by line in the ASCYLIB-Cpp source (model features)
- [MODEL_COMPARISON.md](MODEL_COMPARISON.md) — baseline vs. extended model (with algorithm properties), validation schemes and results
- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) — what was built in each phase and what still needs data or permissions
- [talks/midpoint_poster.pdf](talks/midpoint_poster.pdf) — mid-review poster (Random Forest model, throughput only)
- [talks/completion_poster.pdf](talks/completion_poster.pdf) — final poster (hardware counters, final model, web tool)
- [demos/completion_poster_preview.png](demos/completion_poster_preview.png) — preview image of the final poster
- `demos/completion_app_*.jpg` — screenshots of each section of the live app (https://cds-analyzer.streamlit.app)
- Model evaluation: [../models/throughput_model.EVALUATION.md](../models/throughput_model.EVALUATION.md)
