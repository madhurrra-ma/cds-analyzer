"""Rule-based findings. Every finding states the numbers it is based on.

These are indicators read from throughput and hardware counters. They point to
where a bottleneck is likely; they do not prove its cause.
"""
from __future__ import annotations

import pandas as pd

from .analysis import COND
from .loader import WORKLOAD_NAMES


def _cond(r) -> str:
    return (f"size {int(r['initial_size'])}, {WORKLOAD_NAMES.get(int(r['workload']), 'workload ' + str(int(r['workload'])))}, "
            f"{int(r['update_rate'])} % updates")


def _worst(rows: list[dict], key: str, reverse: bool = True) -> dict:
    return sorted(rows, key=lambda x: x[key], reverse=reverse)[0]


def findings(agg: pd.DataFrame) -> list[dict]:
    out: list[dict] = []
    has = lambda c: c in agg.columns and agg[c].notna().any()  # noqa: E731

    for algo, a in agg.groupby("algorithm"):
        curves = [g.sort_values("threads") for _, g in a.groupby(COND) if g["threads"].nunique() >= 3]
        if not curves:
            continue
        n = len(curves)

        # 1. Never scales
        hit = []
        for g in curves:
            if g["threads"].max() >= 8 and g["speedup"].max() < 1.5:
                hit.append({"c": _cond(g.iloc[0]), "v": g["speedup"].max()})
        if hit:
            w = _worst(hit, "v", reverse=False)
            out.append({"severity": "high", "algorithm": algo, "title": "Does not scale with threads",
                        "evidence": f"Best speedup stays below 1.5× in {len(hit)} of {n} conditions "
                                    f"(lowest: {w['v']:.2f}× at {w['c']}).",
                        "likely": "Threads are serialised by the synchronization scheme."})

        # 2. Throughput collapses past a peak
        hit = []
        for g in curves:
            peak = g.loc[g["mops"].idxmax()]
            last = g.iloc[-1]
            if peak["threads"] < last["threads"] and last["mops"] < 0.8 * peak["mops"] and g["speedup"].max() >= 1.5:
                hit.append({"c": _cond(peak), "v": 100 * (1 - last["mops"] / peak["mops"]),
                            "pt": int(peak["threads"]), "lt": int(last["threads"])})
        if hit:
            w = _worst(hit, "v")
            out.append({"severity": "medium", "algorithm": algo, "title": "Throughput falls after a peak",
                        "evidence": f"In {len(hit)} of {n} conditions throughput at the highest thread count is more than "
                                    f"20 % below its peak (worst: −{w['v']:.0f} % from {w['pt']} to {w['lt']} threads at {w['c']}).",
                        "likely": "Contention on shared data, or more threads than cores."})

        # 3. Sensitive to updates (read-only runs are a different regime, so start from the lowest non-zero rate)
        hit = []
        tmax = a["threads"].max()
        for k, g in a[(a["threads"] == tmax) & (a["update_rate"] > 0)].groupby(["initial_size", "workload"]):
            g = g.sort_values("update_rate")
            if g["update_rate"].nunique() >= 3:
                lo, hi = g.iloc[0], g.iloc[-1]
                if hi["mops"] < lo["mops"] / 5:
                    hit.append({"c": f"size {k[0]}, {WORKLOAD_NAMES.get(k[1], k[1])}", "v": lo["mops"] / hi["mops"],
                                "lo": int(lo["update_rate"]), "hi": int(hi["update_rate"])})
        if hit:
            w = _worst(hit, "v")
            out.append({"severity": "high", "algorithm": algo, "title": "Throughput collapses as updates increase",
                        "evidence": f"At {tmax} threads throughput drops {w['v']:.0f}× between {w['lo']} % and {w['hi']} % "
                                    f"updates ({w['c']}); seen in {len(hit)} size/workload group(s).",
                        "likely": "Writers are serialised, for example by a single lock."})

        # 4. Counter-based indicators
        if has("cache_misses_per_op"):
            hit = []
            for g in curves:
                first, last = g.iloc[0], g.iloc[-1]
                if first["threads"] == 1 and first["cache_misses_per_op"] > 0:
                    growth = last["cache_misses_per_op"] / first["cache_misses_per_op"]
                    if growth >= 3 and last["efficiency"] < 0.6:
                        hit.append({"c": _cond(last), "v": growth, "t": int(last["threads"]), "s": last["speedup"]})
            if hit:
                w = _worst(hit, "v")
                out.append({"severity": "medium", "algorithm": algo, "title": "Cache misses per operation grow with threads",
                            "evidence": f"In {len(hit)} of {n} conditions cache misses per operation rise at least 3× from 1 thread "
                                        f"to the highest count while speedup stays under 60 % of ideal "
                                        f"(largest: {w['v']:.0f}× at {w['c']}, speedup {w['s']:.1f}× on {w['t']} threads).",
                            "likely": "Cache lines are bouncing between cores (shared nodes or lock words)."})
        if has("ipc"):
            hit = []
            for g in curves:
                first, last = g.iloc[0], g.iloc[-1]
                if first["threads"] == 1 and last["ipc"] < 0.6 * first["ipc"]:
                    hit.append({"c": _cond(last), "v": 100 * (1 - last["ipc"] / first["ipc"]),
                                "a": first["ipc"], "b": last["ipc"], "t": int(last["threads"])})
            if hit:
                w = _worst(hit, "v")
                out.append({"severity": "low", "algorithm": algo, "title": "Instructions per cycle drop with threads",
                            "evidence": f"In {len(hit)} of {n} conditions IPC falls by more than 40 % "
                                        f"(largest: {w['a']:.2f} → {w['b']:.2f} at {w['t']} threads, {w['c']}).",
                            "likely": "Cores spend cycles waiting on memory or spinning instead of doing work."})

    # Whole-dataset checks
    noisy = agg[agg["cv_percent"] > 10]
    if len(noisy):
        w = noisy.loc[noisy["cv_percent"].idxmax()]
        out.append({"severity": "low", "algorithm": "all", "title": "Some measurements are noisy",
                    "evidence": f"{len(noisy)} of {len(agg)} configurations vary by more than 10 % between repetitions "
                                f"(highest: {w['cv_percent']:.0f} % for {w['algorithm']} at {int(w['threads'])} threads, {_cond(w)}).",
                    "likely": "Treat small differences in these configurations as within noise."})
    if has("context_switches_per_s"):
        busy = agg[agg["context_switches_per_s"] > 1000]
        if len(busy):
            w = busy.loc[busy["context_switches_per_s"].idxmax()]
            out.append({"severity": "low", "algorithm": "all", "title": "Frequent context switches",
                        "evidence": f"{len(busy)} configurations exceed 1,000 context switches per second "
                                    f"(highest: {w['context_switches_per_s']:.0f}/s for {w['algorithm']} at {int(w['threads'])} threads).",
                        "likely": "Threads are being descheduled: more threads than cores, or blocking locks."})

    # A finding that holds for every algorithm describes the machine or workload, not one algorithm: merge it.
    n_algos = agg["algorithm"].nunique()
    merged: list[dict] = []
    for title in dict.fromkeys(f["title"] for f in out):
        same = [f for f in out if f["title"] == title]
        if n_algos > 1 and len(same) == n_algos and same[0]["algorithm"] != "all":
            merged.append({"severity": same[0]["severity"], "algorithm": "all", "title": title,
                           "evidence": "Seen for every algorithm. " + " ".join(f"{f['algorithm']}: {f['evidence']}" for f in same[:2])
                                       + (" (two examples shown)" if len(same) > 2 else ""),
                           "likely": same[0]["likely"] + " Because it affects every algorithm, the machine or thread count "
                                     "is a more likely cause than any one synchronization scheme."})
        else:
            merged.extend(same)
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(merged, key=lambda f: (order[f["severity"]], f["algorithm"]))


def recommendations(agg: pd.DataFrame) -> pd.DataFrame:
    """Fastest algorithm at the highest thread count for each size / workload / update rate."""
    tmax = agg["threads"].max()
    rows = []
    for k, g in agg[agg["threads"] == tmax].groupby(["initial_size", "workload", "update_rate"]):
        s = g.sort_values("mops", ascending=False)
        close = s[s["mops"] >= 0.95 * s["mops"].iloc[0]]["algorithm"].tolist()
        rows.append({"initial_size": k[0], "workload": WORKLOAD_NAMES.get(k[1], k[1]), "update_rate_percent": k[2],
                     "threads": tmax, "recommended": s["algorithm"].iloc[0], "mops": round(s["mops"].iloc[0], 3),
                     "within_5_percent": ", ".join(close[1:]) or "none"})
    return pd.DataFrame(rows)
