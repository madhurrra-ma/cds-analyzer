"""Train, evaluate and save the throughput model.

    python -m cds.ml.train                         # reference dataset, full comparison
    python -m cds.ml.train --data my_runs.csv      # your own data (several files allowed)
    python -m cds.ml.train --data a.csv --quick    # skip the model comparison

Writes models/throughput_model.joblib, models/evaluation.json, models/EVALUATION.md and plots.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .. import analysis, loader
from . import conformal, evaluate, features, models, shapley

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
MODEL_A = "Ridge + gradient boosting, Model A (identity)"
MODEL_B = "Ridge + gradient boosting, Model B (identity + properties)"
DEFAULT_MODEL = MODEL_B
BASELINE = "Nearest measured configuration (baseline)"
NOTEBOOK = "Random forest, raw inputs and target (earlier notebook)"
MIN_CONFIGS = 40
# Selection rule, fixed before training: lowest selection score wins; candidates within TIE_TOLERANCE
# (relative) of the best are treated as tied and resolved by PREFERENCE (the model whose explanations can
# use the verified algorithmic properties first).
TIE_TOLERANCE = 0.01
PREFERENCE = [MODEL_B, MODEL_A]
CONFORMAL_SCHEMES = ["random", "unseen_threads", "unseen_update_rate", "unseen_size", "unseen_threads_and_update"]


class NotEnoughData(ValueError):
    pass


def counter_leak_check(agg: pd.DataFrame) -> dict | None:
    """Tests whether a hardware counter would help as a model input (random 5-fold, with and without it)."""
    if "cycles_per_op" not in agg.columns:
        return None
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold
    t = agg.dropna(subset=["cycles_per_op"]).reset_index(drop=True)
    y = np.log(t["mops"].to_numpy())
    b = features.base(t)
    out = {}
    for name, M in (("configuration only", b.to_numpy()),
                    ("configuration + cycles per operation", np.column_stack([b.to_numpy(), np.log(t["cycles_per_op"])]))):
        p = np.zeros(len(t))
        for tr, te in KFold(5, shuffle=True, random_state=42).split(M):
            p[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42).fit(M[tr], y[tr]).predict(M[te])
        out[name] = evaluate.metrics(y, p)["typical_error_factor"]
    out["n"] = int(len(t))
    return out


def _choose(scores: dict) -> str:
    best = min(scores.values())
    tied = [n for n, v in scores.items() if v <= best * (1 + TIE_TOLERANCE)]
    for n in PREFERENCE:
        if n in tied:
            return n
    return min(scores, key=scores.get)


def train(table: pd.DataFrame, full: bool = True, log=print) -> tuple[dict, dict]:
    """Returns (artifact, report). `table` has the five inputs and `mops`, one row per configuration."""
    if len(table) < MIN_CONFIGS:
        raise NotEnoughData(f"Only {len(table)} configurations; at least {MIN_CONFIGS} are needed to train a model.")
    if table["threads"].nunique() < 2:
        raise NotEnoughData("The data has a single thread count; a model needs at least two.")

    usable = lambda s: s in ("random", "unseen_threads_and_update") or table[evaluate.GROUP_SCHEMES[s]].nunique() >= 2  # noqa: E731
    compare_schemes = [s for s in ["random", *evaluate.SELECTION_SCHEMES] + (["unseen_workload", "unseen_algorithm"] if full else []) if usable(s)]
    names = list(models.CANDIDATES) if full else [DEFAULT_MODEL]
    results, oofs = {}, {}
    for name in names:
        log(f"evaluating: {name}")
        results[name], oofs[name] = evaluate.evaluate(models.CANDIDATES[name], table, compare_schemes)
    scores = {n: evaluate.selection_score(r) for n, r in results.items()}
    chosen = _choose(scores)
    log(f"selected: {chosen} (score {scores[chosen]:.3f})")

    # Conformal calibration from out-of-fold predictions of the chosen model only.
    cal_oof = dict(oofs[chosen])
    for s in [s for s in CONFORMAL_SCHEMES if s not in cal_oof and usable(s)]:
        log(f"calibrating intervals: {s}")
        _, extra = evaluate.evaluate(models.CANDIDATES[chosen], table, [s])
        cal_oof.update(extra)
    bands = conformal.calibrate(cal_oof, table, evaluate.GROUP_SCHEMES)

    X, y = table[features.INPUTS], np.log(table["mops"].to_numpy())
    model = models.CANDIDATES[chosen]().fit(X, y)
    rng = np.random.default_rng(42)
    background = table.iloc[rng.choice(len(table), min(64, len(table)), replace=False)][features.INPUTS].reset_index(drop=True)
    sample = table.iloc[rng.choice(len(table), min(150, len(table)), replace=False)].reset_index(drop=True)
    log("computing SHAP values")
    shap_global = shapley.global_values(model, sample, background)
    groups = shapley.group_columns(shap_global)
    importance = {g: float(shap_global[g].abs().mean()) for g in groups}

    grid = {c: sorted(int(v) if c != "algorithm" else v for v in table[c].unique()) for c in features.INPUTS}
    digest = hashlib.sha256(pd.util.hash_pandas_object(table.sort_values(features.INPUTS).reset_index(drop=True)).values.tobytes()).hexdigest()[:16]
    meta = {
        "model_name": chosen, "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        "n_configurations": int(len(table)), "data_fingerprint": digest, "sklearn_version": sklearn.__version__,
        "target": "log(throughput in Mops/s)", "feature_columns": list(model.features(X.head(1)).columns),
        "uses_properties": bool(getattr(model, "properties", False)), "grid": grid, "bands": bands,
        "alpha": conformal.ALPHA, "importance": importance, "selection_score": scores[chosen], "full_comparison": bool(full),
    }
    artifact = {"model": model, "meta": meta, "background": background, "train_table": table.reset_index(drop=True),
                "shap_global": shap_global}

    def strip(r):
        return {s: {k: v for k, v in m.items() if k != "per_fold" or s in ("unseen_size", "unseen_threads", "unseen_update_rate", "unseen_algorithm")}
                for s, m in r.items()}
    report = {"meta": meta, "schemes": compare_schemes, "scores": scores, "results": {n: strip(r) for n, r in results.items()},
              "oof": {n: {s: o.assign(**{c: table[c].to_numpy()[o["row"]] for c in features.INPUTS}).to_dict("list")
                          for s, o in oofs[n].items() if s in ("random", "unseen_size", "unseen_threads", "unseen_update_rate")}
                      for n in results if n in (chosen, NOTEBOOK)},
              "shap_global": shap_global.to_dict("list")}
    return artifact, report


# ----------------------------------------------------------------------------- outputs
BAND_LABEL = {"grid": "All input values measured", "size_interp": "List size between measured sizes",
              "size_extrap": "List size outside measured range", "threads_interp": "Thread count between measured counts",
              "threads_extrap": "Thread count outside measured range", "update_interp": "Update rate between measured rates",
              "update_extrap": "Update rate outside measured range", "threads_update_joint": "New thread count and new update rate together"}
SCHEME_LABEL = {"random": "Random 5-fold", "unseen_size": "Unseen list size", "unseen_threads": "Unseen thread count",
                "unseen_update_rate": "Unseen update rate", "unseen_algorithm": "Unseen algorithm", "unseen_workload": "Unseen workload",
                "unseen_threads_and_update": "Unseen thread count and update rate"}


def write_markdown(report: dict, path: Path, leak: dict | None = None) -> None:
    m, res = report["meta"], report["results"]
    L = ["# Throughput model: evaluation", "",
         f"- Trained: {m['trained_at']} on {m['n_configurations']:,} configurations (data fingerprint `{m['data_fingerprint']}`)",
         f"- Selected model: **{m['model_name']}**",
         "- Target: log(throughput in Mops/s). Inputs: algorithm, list size, threads, workload, update rate.",
         "- Error measure: *typical error factor* = median of max(predicted/measured, measured/predicted). "
         "1.10 means a typical prediction is within 10 %.", "",
         "## Typical error factor by validation scheme (lower is better)", "",
         "Each column removes every configuration with one value of that input from training and predicts it.", ""]
    schemes = [s for s in report["schemes"] if any(s in r for r in res.values())]
    L.append("| Model | Selection score | " + " | ".join(SCHEME_LABEL[s] for s in schemes) + " |")
    L.append("|---|---|" + "---|" * len(schemes))
    for n in sorted(res, key=lambda k: report["scores"][k]):
        mark = "**" if n == m["model_name"] else ""
        L.append(f"| {mark}{n}{mark} | {report['scores'][n]:.3f} | " +
                 " | ".join(f"{res[n][s]['typical_error_factor']:.2f}" if s in res[n] else "–" for s in schemes) + " |")
    L += ["", "Selection score = geometric mean over unseen size, unseen thread count and unseen update rate. "
              "It was fixed before looking at results. Random-split accuracy was deliberately not used to choose the model.", ""]
    sel = res[m["model_name"]]
    L += ["## Selected model in detail", "", "| Scheme | Typical error | 90th-percentile error | Within 25 % | Within 2× | R² (log) | R² (raw Mops/s) | Bias |",
          "|---|---|---|---|---|---|---|---|"]
    for s in schemes:
        if s in sel:
            r = sel[s]
            L.append(f"| {SCHEME_LABEL[s]} | {r['typical_error_factor']:.2f}× | {r['p90_error_factor']:.2f}× | {r['within_25_percent']:.0f} % | "
                     f"{r['within_factor_2']:.0f} % | {r['r2_log']:.3f} | {r['r2_raw']:.3f} | {r['bias_factor']:.2f}× |")
    for s in ("unseen_size", "unseen_threads", "unseen_update_rate"):
        if s in sel and "per_fold" in sel[s]:
            L += ["", f"**{SCHEME_LABEL[s]}, by held-out value:** " +
                  ", ".join(f"{f}: {v['typical_error_factor']:.2f}×" for f, v in sel[s]["per_fold"].items())]
    L += ["", "## Prediction intervals (split conformal, nominal 90 %)", "",
          "Interval = predicted × [low factor, high factor]. Factors are conformal quantiles of log(measured/predicted) on held-out "
          "configurations of the same kind, with the finite-sample correction. *Measured coverage* tests each held-out group against an "
          "interval calibrated on the other groups only; it is the honest estimate of how often the interval contains the truth.", "",
          "| Kind of query | Interval factors | Measured coverage | Held-out groups | Configurations |", "|---|---|---|---|---|"]
    for k, b in m["bands"].items():
        cov = f"{b['coverage_percent']:.0f} %" if b.get("coverage_testable") else "not testable (one group)"
        L.append(f"| {BAND_LABEL.get(k, k)} | {np.exp(b['lo']):.2f}× to {np.exp(b['hi']):.2f}× | {cov} | {b['n_groups']} | {b['n']} |")
    L += ["", "Coverage below 90 % for a kind means its interval is too narrow for genuinely new values; the app shows the measured "
              "coverage next to every interval instead of claiming 90 %.", "",
          "## SHAP: mean absolute contribution by feature group (log scale)", ""]
    for k, v in sorted(m["importance"].items(), key=lambda kv: -kv[1]):
        L.append(f"- {k}: {v:.2f} (a typical factor of {np.exp(v):.2f}× on throughput)")
    if leak:
        a, b = leak["configuration only"], leak["configuration + cycles per operation"]
        L += ["", "## Hardware counters as model inputs: tested, not used", "",
              f"On the laptop data ({leak['n']} configurations with perf counters), random 5-fold typical error:", "",
              f"- configuration only: {a:.2f}×",
              f"- configuration + cycles per operation: {b:.2f}×", "",
              f"Adding the counter changed the error by {abs(a - b) / a * 100:.0f} %. Counters are also measured during the run itself, so they "
              "do not exist for a configuration that has not been run yet. For both reasons they are not predictors here; "
              "the app uses them to diagnose runs that were measured."]
    L += ["", "## Limits", "",
          "- Only three list sizes exist, so each 'unseen size' test rests on two training sizes. More sizes would tighten this.",
          "- The model was chosen using these same held-out tests; with three sizes there is no further untouched test set, so the reported errors are slightly optimistic.",
          "- Algorithmic properties did not improve accuracy for known algorithms (docs/MODEL_COMPARISON.md); for a held-out algorithm they "
          "fail when it has a property no other algorithm has. The app therefore predicts only for algorithms in the training data.",
          "- One machine. Absolute throughput does not transfer to other hardware; relative behaviour (speedup, ranking) transfers better.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def write_plots(report: dict, folder: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    INK, MUT, NAVY, TEAL, ORG = "#16263F", "#5B6B80", "#1F4E9C", "#0E9AA7", "#E07B39"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA8B8",
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUT, "ytick.color": MUT,
                         "axes.grid": True, "grid.color": "#E3E9F0", "axes.axisbelow": True})
    m, res, made = report["meta"], report["results"], []

    # 1. model comparison
    schemes = [s for s in ("random", "unseen_size", "unseen_threads", "unseen_update_rate") if s in res[m["model_name"]]]
    names = sorted(res, key=lambda k: -report["scores"][k])
    if len(names) > 1:
        fig, axs = plt.subplots(1, len(schemes), figsize=(3.6 * len(schemes), 0.5 * len(names) + 1.6), sharey=True)
        for ax, s in zip(np.atleast_1d(axs), schemes):
            vals = [res[n][s]["typical_error_factor"] for n in names]
            ax.barh(range(len(names)), vals, color=[TEAL if n == m["model_name"] else NAVY for n in names], height=0.6)
            for i, v in enumerate(vals):
                ax.text(v * 1.04, i, f"{v:.2f}×", va="center", fontsize=9.5)
            ax.set_xscale("log"); ax.set_xlim(1, max(vals) * 1.7); ax.set_title(SCHEME_LABEL[s], fontsize=11); ax.grid(axis="y", visible=False)
            ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace(" (earlier notebook)", "*").replace(", ", ",\n", 1) if len(n) > 34 else n for n in names], fontsize=9)
        fig.suptitle("Typical error factor on held-out configurations (log scale; teal = selected)", fontsize=12, y=0.99)
        fig.tight_layout(); fig.savefig(folder / "model_comparison.png", dpi=160, facecolor="white"); plt.close(fig); made.append("model_comparison.png")

    # 2. predicted vs measured, selected model (and earlier notebook model on unseen size)
    panels = [(m["model_name"], s) for s in schemes]
    if models_have(report, NOTEBOOK, "unseen_size") and NOTEBOOK != m["model_name"]:
        panels.append((NOTEBOOK, "unseen_size"))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.9))
    colors = {0: NAVY, 1: TEAL, 2: ORG}
    for ax, (n, s) in zip(np.atleast_1d(axs), panels):
        o = report["oof"][n][s]
        y, p, size = np.exp(o["y_log"]), np.exp(o["p_log"]), np.array(o["initial_size"])
        lo, hi = min(y.min(), p.min()) * 0.6, max(y.max(), p.max()) * 1.6
        ax.plot([lo, hi], [lo, hi], ls="--", color="#9AA8B8", lw=1.4)
        for i, v in enumerate(sorted(set(size))):
            k = size == v
            ax.scatter(y[k], p[k], s=9, alpha=0.6, color=colors.get(i, MUT), label=f"size {v:,}", linewidths=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(("Earlier RF: " if n == NOTEBOOK else "") + SCHEME_LABEL[s] + f"\ntypical error {res[n][s]['typical_error_factor']:.2f}×", fontsize=10.5)
        ax.set_xlabel("Measured (Mops/s)")
    np.atleast_1d(axs)[0].set_ylabel("Predicted (Mops/s)"); np.atleast_1d(axs)[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(folder / "predicted_vs_measured.png", dpi=160, facecolor="white"); plt.close(fig); made.append("predicted_vs_measured.png")

    # 3. input importance
    imp = sorted(m["importance"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh([k for k, _ in imp], [v for _, v in imp], color=NAVY, height=0.55)
    for i, (_, v) in enumerate(imp):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=10)
    ax.set_xlabel("Mean |Shapley value| on log throughput"); ax.grid(axis="y", visible=False); ax.set_xlim(0, max(v for _, v in imp) * 1.15)
    fig.tight_layout(); fig.savefig(folder / "input_importance.png", dpi=160, facecolor="white"); plt.close(fig); made.append("input_importance.png")

    # 4. SHAP summary: one dot per sampled configuration and feature group
    sg = report.get("shap_global")
    if sg:
        sg = pd.DataFrame(sg)
        groups = sorted(shapley.group_columns(sg), key=lambda g: sg[g].abs().mean())
        fig, ax = plt.subplots(figsize=(7, 0.55 * len(groups) + 1.4))
        rng = np.random.default_rng(0)
        size_colour = np.log2(sg["input_initial_size"].astype(float))
        for i, g in enumerate(groups):
            x = np.log10(np.exp(sg[g].to_numpy()))
            sc = ax.scatter(x, i + rng.uniform(-0.28, 0.28, len(x)), c=size_colour, cmap="viridis", s=10, alpha=0.75, linewidths=0)
        ax.axvline(0, color="#9AA8B8", lw=1)
        ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups); ax.grid(axis="y", visible=False)
        ticks = [t for t in (-2, -1, -0.301, 0, 0.301, 1, 2) if np.log10(np.exp(sg[groups].abs().to_numpy().max())) * 1.1 >= abs(t)]
        ax.set_xticks(ticks); ax.set_xticklabels([f"×{10 ** t:.3g}" for t in ticks])
        ax.set_xlabel("SHAP value: effect on predicted throughput")
        cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("log2 list size")
        fig.tight_layout(); fig.savefig(folder / "shap_summary.png", dpi=160, facecolor="white"); plt.close(fig); made.append("shap_summary.png")
    return made


def models_have(report: dict, name: str, scheme: str) -> bool:
    return name in report["oof"] and scheme in report["oof"][name]


def backup(model_path: Path) -> Path | None:
    """Copy an existing model and its reports to models/backup_<timestamp>/ before it is overwritten."""
    model_path = Path(model_path)
    if not model_path.exists():
        return None
    import shutil
    dest = model_path.parent / f"backup_{dt.datetime.now():%Y%m%d-%H%M%S}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in model_path.parent.glob(model_path.stem + "*"):
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, dest / f.name)
    return dest


def save(artifact: dict, report: dict, model_path: Path, leak: dict | None = None, keep_backup: bool = True) -> None:
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if keep_backup:
        b = backup(model_path)
        if b:
            print(f"backed up the previous model to {b}")
    joblib.dump(artifact, model_path, compress=3)
    stem = model_path.with_suffix("")
    report = {**report, "counter_leak_check": leak}
    Path(f"{stem}.evaluation.json").write_text(json.dumps(report, default=float), encoding="utf-8")
    write_markdown(report, model_path.parent / (model_path.stem + ".EVALUATION.md"), leak)
    write_plots(report, model_path.parent / (model_path.stem + "_plots"))


def table_from_files(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    df, _ = loader.load([(Path(p).name, p) for p in paths])
    agg = analysis.aggregate(df)
    return features.config_table(agg), agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data" / "reference_cluster.csv")], help="raw per-run benchmark CSV file(s)")
    ap.add_argument("--out", default=str(MODEL_DIR / "throughput_model.joblib"))
    ap.add_argument("--quick", action="store_true", help="train the default model family without comparing alternatives")
    a = ap.parse_args()
    table, agg = table_from_files(a.data)
    print(f"{len(table):,} configurations from {len(a.data)} file(s)")
    artifact, report = train(table, full=not a.quick)
    leak = counter_leak_check(agg)
    if leak is None and (ROOT / "data" / "sample_laptop_perf.csv").exists():
        leak = counter_leak_check(table_from_files([ROOT / "data" / "sample_laptop_perf.csv"])[1])
    save(artifact, report, Path(a.out), leak)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
