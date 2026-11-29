"""Do algorithmic properties improve throughput prediction? Baseline-versus-extended experiment.

    python -m cds.ml.experiments            # writes docs/MODEL_COMPARISON.md and models/feature_experiment.json

Every variant uses the same architecture (Ridge trend + gradient-boosted residuals), the same
configuration table and exactly the same validation folds; only the input feature groups differ.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import algo_properties as ap
from . import evaluate, features, models
from .train import ROOT, table_from_files

SCHEMES = ["random", "unseen_threads", "unseen_update_rate", "unseen_size", "unseen_workload", "unseen_algorithm"]
LABEL = {"random": "Random 5-fold", "unseen_threads": "Unseen thread count", "unseen_update_rate": "Unseen update rate",
         "unseen_size": "Unseen list size", "unseen_workload": "Unseen workload", "unseen_algorithm": "Unseen algorithm"}
A, B = "A: configuration + identity (baseline)", "B: configuration + identity + properties (extended)"


def run(table: pd.DataFrame, log=print) -> dict:
    out = {"n_configurations": int(len(table)), "feature_sets": {}, "paired_B_vs_A": {}, "group_ablation": {},
           "property_ablation": {}, "per_algorithm_unseen": {}}
    oofs = {}

    def ev(name, kw, schemes):
        t0 = time.time()
        res, oof = evaluate.evaluate(lambda: models.Hybrid(**kw), table, schemes)
        log(f"{name}: {time.time() - t0:.0f} s")
        return res, oof

    for name, kw in models.FEATURE_SETS.items():
        res, oofs[name] = ev(name, kw, SCHEMES)
        out["feature_sets"][name] = res

    for s in SCHEMES:
        out["paired_B_vs_A"][s] = evaluate.paired(oofs[A][s], oofs[B][s])

    # held-out algorithm, one row per algorithm
    for name in (A, B, "C: configuration + properties, no identity"):
        out["per_algorithm_unseen"][name] = {f: {k: m[k] for k in ("typical_error_factor", "mape_percent", "bias_factor")}
                                            for f, m in out["feature_sets"][name]["unseen_algorithm"]["per_fold"].items()}

    # drop one feature group from B
    for group, cols in features.CONFIG_GROUPS.items():
        res, _ = ev(f"B without {group}", dict(identity=True, properties=True, drop=tuple(cols)), SCHEMES[:4])
        out["group_ablation"][f"B without {group}"] = res
    out["group_ablation"]["B without identity (= C)"] = out["feature_sets"]["C: configuration + properties, no identity"]
    out["group_ablation"]["B without properties (= A)"] = out["feature_sets"][A]

    # drop one property from C (no identity), where properties are the only description of the algorithm
    for p in features.PROP_NAMES:
        res, _ = ev(f"C without {p}", dict(identity=False, properties=True, drop=(p,)), ["random", "unseen_algorithm"])
        out["property_ablation"][p] = res
    out["property_ablation"]["(none dropped)"] = {s: out["feature_sets"]["C: configuration + properties, no identity"][s]
                                                  for s in ("random", "unseen_algorithm")}

    M = np.array([[ap.P[a]["features"][f] for f in ap.FEATURES] for a in ap.ALGORITHMS])
    out["design"] = {"distinct_property_vectors": int(len({tuple(r) for r in M})),
                     "rank_intercept_plus_properties": int(np.linalg.matrix_rank(np.column_stack([np.ones(len(M)), M]))),
                     "n_algorithms": len(M)}
    return out


def _strip(res: dict) -> dict:
    return {s: {k: v for k, v in m.items() if k != "per_fold"} | ({"per_fold": m["per_fold"]} if s == "unseen_algorithm" else {})
            for s, m in res.items()}


def markdown(r: dict) -> str:
    fs, pr = r["feature_sets"], r["paired_B_vs_A"]
    d = r["design"]
    L = ["# Do algorithmic properties improve throughput prediction?", "",
         f"{r['n_configurations']:,} configurations of the cluster reference dataset. All variants: Ridge trend + gradient-boosted "
         "residuals, log(throughput) target unless stated, identical validation folds. Properties are the nine binary features in "
         "`docs/ALGORITHM_PROPERTIES.md`, verified in the source.", "",
         "## Why overlap with the algorithm identity is expected", "",
         f"The {d['n_algorithms']} algorithms have {d['distinct_property_vectors']} distinct property vectors, and the matrix "
         f"[intercept | properties] has rank {d['rank_intercept_plus_properties']}. The properties therefore determine the algorithm "
         "exactly: for algorithms present in training they can re-express the identity but cannot add information. They can only "
         "matter (a) through regularisation, by letting similar algorithms share coefficients, or (b) for an algorithm absent from training.", "",
         "## Typical error factor by validation scheme (lower is better)", "",
         "Typical error factor = median of max(predicted/measured, measured/predicted).", "",
         "| Feature set | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
    for n, res in fs.items():
        L.append(f"| {n} | " + " | ".join(f"{res[s]['typical_error_factor']:.3f}" for s in SCHEMES) + " |")
    for metric, title, fmt in (("mae_mops", "MAE (Mops/s)", "{:.3f}"), ("rmse_mops", "RMSE (Mops/s)", "{:.2f}"),
                               ("mape_percent", "MAPE (%)", "{:.1f}"), ("r2_log", "R² on log throughput", "{:.3f}"),
                               ("r2_raw", "R² on raw Mops/s", "{:.3f}")):
        L += ["", f"### {title}", "", "| Feature set | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
        for n, res in fs.items():
            L.append(f"| {n} | " + " | ".join(fmt.format(res[s][metric]) for s in SCHEMES) + " |")
    L += ["", "MAPE and raw-scale RMSE/R² are dominated by a few configurations (MAPE by over-predicted very slow ones, RMSE and raw R² "
              "by the fastest ones), so the log-scale measures are the primary ones.", "",
          "## Paired comparison, Model B minus Model A", "",
          "Mean difference in absolute log error on the same held-out configurations; negative means B is more accurate. "
          "95 % interval from 2,000 bootstrap resamples of configurations.", "",
          "| Scheme | Mean difference | 95 % interval | B closer | Identical | Configurations |", "|---|---|---|---|---|---|"]
    for s in SCHEMES:
        p = pr[s]
        L.append(f"| {LABEL[s]} | {p['mean_diff_abs_log_error']:+.4f} | {p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f} | "
                 f"{p['b_closer_percent']:.0f} % | {p['identical_percent']:.0f} % | {p['n']} |")
    L += ["", "## Held-out algorithm, one fold per algorithm", "",
          "| Held-out algorithm | A typical error | B typical error | C typical error | A bias | B bias | C bias |", "|---|---|---|---|---|---|---|"]
    pa = r["per_algorithm_unseen"]
    names = list(pa)
    for f in pa[names[0]]:
        L.append(f"| {f} | " + " | ".join(f"{pa[n][f]['typical_error_factor']:.2f}×" for n in names) + " | " +
                 " | ".join(f"{pa[n][f]['bias_factor']:.2f}×" for n in names) + " |")
    L += ["", "Bias factor > 1 means the model predicts too high on average. A property that only the held-out algorithm has "
              "(for example `search_locks` for LL_COUPLING) never varies in training, so no model can learn its effect.", "",
          "## Ablation: drop one feature group from Model B", "",
          "| Variant | " + " | ".join(LABEL[s] for s in SCHEMES[:4]) + " |", "|---|" + "---|" * 4]
    L.append(f"| Model B (all groups) | " + " | ".join(f"{fs[B][s]['typical_error_factor']:.3f}" for s in SCHEMES[:4]) + " |")
    for n, res in r["group_ablation"].items():
        L.append(f"| {n} | " + " | ".join(f"{res[s]['typical_error_factor']:.3f}" for s in SCHEMES[:4]) + " |")
    L += ["", "## Ablation: drop one property from Model C (properties are the only algorithm description)", "",
          "| Dropped property | Random 5-fold | Unseen algorithm |", "|---|---|---|"]
    for p, res in r["property_ablation"].items():
        L.append(f"| {p} | {res['random']['typical_error_factor']:.3f} | {res['unseen_algorithm']['typical_error_factor']:.3f} |")
    L += ["", "With identity absent, dropping a property merges algorithms that differ only in that property, so the random-split "
              "error shows which properties are needed to tell the algorithms apart.", ""]
    return "\n".join(L)


def main() -> None:
    table, _ = table_from_files([ROOT / "data" / "reference_cluster.csv"])
    r = run(table)
    save = {k: (v if k not in ("feature_sets", "group_ablation", "property_ablation") else {n: _strip(x) for n, x in v.items()})
            for k, v in r.items()}
    (ROOT / "models" / "feature_experiment.json").write_text(json.dumps(save, indent=1, default=float), encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "MODEL_COMPARISON.md").write_text(markdown(r), encoding="utf-8")
    print("wrote docs/MODEL_COMPARISON.md and models/feature_experiment.json")


if __name__ == "__main__":
    main()
