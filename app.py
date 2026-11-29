"""Concurrent Data Structure Analyzer: upload benchmark CSVs, get graphs, comparison and findings.

Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from cds import algo_properties, analysis, catalog, charts, compare, hwdata, loader, rules, scriptgen
from views import ai_view, ml_view, report_view
from cds.loader import WORKLOAD_NAMES

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Concurrent Data Structure Analyzer", layout="wide")


@st.cache_data(show_spinner=False)
def reference():
    df, _ = loader.load([("reference_cluster.csv", DATA / "reference_cluster.csv")])
    return analysis.aggregate(df)


@st.cache_data(show_spinner=False)
def analyse(files: tuple, duration_ms: float):
    df, report = loader.load([(n, pd.io.common.BytesIO(b)) for n, b in files])
    return df, report, analysis.aggregate(df, duration_ms)


def wl(code) -> str:
    return WORKLOAD_NAMES.get(int(code), f"Workload {code}")


# ---------------------------------------------------------------- sidebar
st.sidebar.header("1. Your data")
uploads = st.sidebar.file_uploader("Benchmark CSV files (one row per run)", type="csv", accept_multiple_files=True)
DATASETS = ["PARAM Ananta cluster", "Laptop"]
bundled = st.sidebar.radio("Or use bundled data", DATASETS, disabled=bool(uploads), help="Used only when no file is uploaded.")
use_cluster_hw = not uploads and bundled == DATASETS[0]
use_sample = not uploads and bundled == DATASETS[1]
use_reference = False
duration_ms = st.sidebar.number_input("Run duration in ms (used when the CSV has no duration column)", 100, 600000, 4000, 100)

st.title("Concurrent Data Structure Analyzer")
st.caption("Performance of six ASCYLIB concurrent linked lists on PARAM Ananta (IIT Gandhinagar) with hardware counters: "
           "measured analysis, predictions from a trained model, and an evidence-based explanation written by a language model.")

if uploads:
    files = tuple((u.name, u.getvalue()) for u in uploads)
    source_name = ", ".join(u.name for u in uploads)
elif use_sample:
    files = (("sample_laptop_perf.csv", (DATA / "sample_laptop_perf.csv").read_bytes()),)
    source_name = "bundled laptop run"
else:
    if not hwdata.MEASUREMENTS.exists():
        hwdata.write()
    files = ((hwdata.MEASUREMENTS.name, hwdata.MEASUREMENTS.read_bytes()),)
    source_name = "bundled PARAM Ananta hardware-counter dataset (LL_COUPLING from recovery job 7848)"

try:
    df, report, agg = analyse(files, float(duration_ms))
except loader.BadCSV as e:
    st.error(str(e))
    st.stop()
ref = reference()
ov = analysis.overview(df, agg)
found = rules.findings(agg)  # computed once per run and shared by every section

# ---------------------------------------------------------------- filters
st.sidebar.header("2. Condition to plot")
size = st.sidebar.selectbox("Initial size", ov["sizes"], index=min(1, len(ov["sizes"]) - 1))
workload = st.sidebar.selectbox("Workload", ov["workloads"], format_func=wl)
upd_opts = sorted(agg[(agg["initial_size"] == size) & (agg["workload"] == workload)]["update_rate"].unique())
if not upd_opts:
    st.warning("No runs for this size and workload. Choose another combination.")
    st.stop()
update = st.sidebar.selectbox("Update rate (%)", upd_opts, index=len(upd_opts) // 2)
sel = agg[(agg["initial_size"] == size) & (agg["workload"] == workload) & (agg["update_rate"] == update)]
cond_label = f"size {size}, {wl(workload)}, {update} % updates"



@st.cache_data(show_spinner=False)
def cluster_hardware() -> dict:
    return json.loads(hwdata.HARDWARE.read_text(encoding="utf-8")) if hwdata.HARDWARE.exists() else hwdata.hardware()


grouped = bool(report.get("measurement_groups"))
logical_cpus = st.session_state.get("logical_cpus") or (16 if use_sample else None) or \
    (cluster_hardware()["nodes"]["node1"]["logical_cpus"] if use_cluster_hw else None)

sections = st.tabs(["A · Benchmark analysis", "B · ML predictions", "C · AI explanation", "D · Report", "Reference"])
with sections[0]:
    st.caption("**Measured results and rule-based findings**: everything in this section is computed directly from the "
               "benchmark files with fixed formulas and rules. No AI is involved.")
    analysis_tabs = st.tabs(["Overview", "Scalability", "Updates and workload", "Hardware counters",
                             "Compare with cluster", "Findings", "Tables"])
with sections[4]:
    reference_tabs = st.tabs(["Algorithms", "System", "Collect data"])
tabs = list(analysis_tabs) + list(reference_tabs)

# ---------------------------------------------------------------- overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Runs used", f"{report['rows_used']:,}")
    c[1].metric("Configurations", f"{report['configurations']:,}")
    c[2].metric("Algorithms", len(ov["algorithms"]))
    if grouped:
        c[3].metric("Runs per configuration", f"{report['min_reps']}" if report["min_reps"] == report["max_reps"] else f"{report['min_reps']} to {report['max_reps']}",
                    help=f"Measurement groups ({', '.join(report['measurement_groups'])}) were collected in separate executions; "
                         "each group has its own repetitions and its own throughput.")
    else:
        c[3].metric("Repetitions", f"{report['min_reps']} to {report['max_reps']}" if report["min_reps"] != report["max_reps"] else report["min_reps"])
    c[4].metric("Median run-to-run variation", f"{ov['median_cv_percent']:.1f} %")
    dropped = report["rows_read"] - report["rows_used"]
    if dropped:
        st.warning(f"{dropped} row(s) were left out: {report['failed_runs']} failed runs, "
                   f"{report['bad_values']} with missing or non-positive values, {report['duplicates']} duplicates.")
    else:
        st.success("Every row passed validation: no failed runs, missing values or duplicates.")
    for msg in report["skipped_files"]:
        st.warning("Skipped: " + msg)
    if use_cluster_hw:
        with st.expander("Provenance and validation of the PARAM Ananta hardware dataset"):
            built, log = hwdata.build()
            v = hwdata.validate(built, hwdata.manifest()["expected"])
            for r in log["replacements"]:
                st.markdown(f"- **{r['algorithm']}:** {r['removed_records']:,} records of job(s) {r['removed_job_ids']} replaced by "
                            f"{r['added_records']:,} records of job(s) {r['added_job_ids']} (`{r['file']}`, built with `{r['build_flags']}`). "
                            "Raw files are kept unchanged in `data/cluster_hw/raw/`.")
            st.dataframe(pd.DataFrame([{"Check": k, "Passed": "yes" if x["passed"] else "NO", "Detail": str(x["detail"])}
                                       for k, x in v["checks"].items()]), width="stretch", hide_index=True)
            runs = cluster_hardware()["runs"]
            st.dataframe(pd.DataFrame([{"Algorithm": a, **r} for a, r in runs.items()]), width="stretch", hide_index=True)
            st.caption("LL_COUPLING was built with -DNO_SET_CPU (ASCYLIB's own thread pinning disabled); the other five use the default "
                       "build. Keep this difference in mind when comparing LL_COUPLING with the others.")
    st.markdown(
        f"- **Algorithms:** {', '.join(ov['algorithms'])}\n"
        f"- **Initial sizes:** {', '.join(map(str, ov['sizes']))}\n"
        f"- **Threads:** {', '.join(map(str, ov['threads']))}\n"
        f"- **Workloads:** {', '.join(wl(w) for w in ov['workloads'])}\n"
        f"- **Update rates (%):** {', '.join(map(str, ov['update_rates']))}\n"
        f"- **Hardware counters:** {', '.join(report['counters']) or 'none in this upload'}"
        + (f"\n- **Measurement groups (separate executions):** {', '.join(report['measurement_groups'])}" if grouped else "")
    )
    if report.get("empty_counters"):
        st.caption(f"Ignored because every value is zero: {', '.join(report['empty_counters'])}. "
                   "User-mode-only perf events (':u') do not count kernel activity such as context switches.")

# ---------------------------------------------------------------- scalability
with tabs[1]:
    st.subheader(f"Throughput vs. threads, {cond_label}")
    st.plotly_chart(charts.lines(sel, "threads", "mops", "Throughput (Mops/s)", "Threads", error="mops_sd",
                                 vline=logical_cpus), width="stretch")
    st.caption("Mean of the repetitions; error bars are ± 1 standard deviation."
               + (f" The dotted line marks {logical_cpus} logical CPUs; thread counts to its right are oversubscribed."
                  if logical_cpus and sel["threads"].max() > logical_cpus else ""))
    st.subheader(f"Speedup vs. threads, {cond_label}")
    if sel["speedup"].notna().any():
        st.plotly_chart(charts.lines(sel, "threads", "speedup", "Speedup over 1 thread", "Threads", ideal=True), width="stretch")
    else:
        st.info("Speedup needs a 1-thread run for this condition.")

# ---------------------------------------------------------------- updates / workload
with tabs[2]:
    tsel = st.select_slider("Threads", options=ov["threads"], value=ov["threads"][-1])
    u = agg[(agg["initial_size"] == size) & (agg["workload"] == workload) & (agg["threads"] == tsel)]
    st.subheader(f"Throughput vs. update rate, size {size}, {wl(workload)}, {tsel} threads")
    if u["update_rate"].nunique() >= 2:
        st.plotly_chart(charts.lines(u, "update_rate", "mops", "Throughput (Mops/s, log scale)", "Update rate (%)",
                                     error="mops_sd", log_y=True), width="stretch")
    else:
        st.info("Only one update rate was run for this size and workload.")
    st.subheader("Skewed relative to uniform workload")
    piv = agg.pivot_table(index=["algorithm", "initial_size", "update_rate", "threads"], columns="workload", values="mops")
    if {0, 2} <= set(piv.columns):
        piv = piv.dropna(subset=[0, 2])
        piv["ratio"] = piv[2] / piv[0]
        t = piv.groupby("algorithm")["ratio"].agg(median_ratio="median", matched_configurations="count").round(3)
        st.dataframe(t, width="stretch")
        st.caption(f"Ratio = skewed throughput ÷ uniform throughput for the same configuration. "
                   f"{100 * (piv['ratio'] < 1).mean():.0f} % of {len(piv)} matched configurations are slower under the skewed workload.")
    else:
        st.info("Needs both uniform (0) and skewed (2) runs.")

# ---------------------------------------------------------------- counters
with tabs[3]:
    metrics = {"cache_misses_per_op": "Cache misses per operation", "ipc": "Instructions per cycle (IPC)",
               "cache_miss_rate": "Cache miss rate (misses ÷ references)", "cycles_per_op": "CPU cycles per operation",
               "instructions_per_op": "Instructions per operation", "cache_references_per_op": "Cache references per operation",
               "branches_per_op": "Branches per operation",
               "branch_miss_rate": "Branch miss rate (branch misses ÷ branches)", "branch_misses_per_op": "Branch misses per operation",
               "cpu_frequency_ratio": "Cycles ÷ reference cycles (effective clock relative to nominal)",
               "l1d_load_miss_rate": "L1 data-cache load miss rate", "llc_load_miss_rate": "Last-level-cache load miss rate",
               "mem_loads_per_op": "Memory loads per operation", "mem_stores_per_op": "Memory stores per operation",
               "page_faults_per_s": "Page faults per second", "context_switches_per_s": "Context switches per second",
               "cpu_migrations_per_s": "CPU migrations per second", "topdown_be_bound_share": "Top-down: back-end bound share",
               "topdown_bad_spec_share": "Top-down: bad speculation share"}
    avail = {k: v for k, v in metrics.items() if k in agg.columns and agg[k].notna().any() and (agg[k] != 0).any()}
    with st.expander("Which hardware metrics are available, and their status"):
        st.dataframe(catalog.metric_status(report), width="stretch", hide_index=True)
    if not avail:
        st.info("This upload has no hardware-counter columns. Collect them with `perf stat` and include "
                "cycles, instructions, cache_references and cache_misses columns to enable this tab.")
    else:
        st.caption(f"Condition: {cond_label}. Counters are totals for the whole process, including list initialisation, "
                   "so per-operation values are approximate."
                   + (" Measurement groups were separate executions: every counter is divided by the throughput of its own group's "
                      "runs, and ratios are only formed within a group." if grouped else ""))
        if grouped:
            with st.expander("Throughput of each measurement group (separate executions of the same configuration)"):
                gm = df[(df["initial_size"] == size) & (df["workload"] == workload) & (df["update_rate"] == update)]
                gt = gm.pivot_table(index=["algorithm", "threads"], columns="measurement_group", values="mops", aggfunc="mean").reset_index()
                st.dataframe(gt.round(4), width="stretch", hide_index=True)
                st.caption("Mean Mops/s over the three repetitions of each group. Close agreement between groups means perf did not "
                           "change the benchmark's behaviour; large differences flag unstable configurations.")
        for k, label in avail.items():
            st.subheader(label)
            st.plotly_chart(charts.lines(sel, "threads", k, label, "Threads", log_y=k.endswith("_per_op")), width="stretch")
        dec = analysis.scaling_decomposition(agg)
        dec = dec[(dec["initial_size"] == size) & (dec["workload"] == workload) & (dec["update_rate"] == update)] if len(dec) else dec
        if len(dec):
            st.subheader("Where the extra CPU cycles per operation go")
            tsel_d = st.select_slider("Threads", options=sorted(dec["threads"].unique()), value=int(dec["threads"].max()), key="dec_threads")
            show = dec[dec["threads"] == tsel_d][["algorithm", "speedup", "cycle_growth", "work_growth", "stall_growth"]]
            st.dataframe(show.rename(columns={"cycle_growth": "cycles per op vs 1 thread", "work_growth": "instructions per op vs 1 thread",
                                              "stall_growth": "cycles per instruction vs 1 thread"}).round(2), width="stretch", hide_index=True)
            st.caption("Cycles per operation = instructions per operation × cycles per instruction, so the first column is the product "
                       "of the other two. More instructions per operation means extra work (retries, spinning, waiting loops). "
                       "More cycles per instruction means the processor is stalling (for example waiting on memory). "
                       "This split is measured; the cause of each part is not.")

# ---------------------------------------------------------------- compare
with tabs[4]:
    m = compare.matched(agg, ref)
    rank = compare.ranking_agreement(m)
    s = compare.summary(m, rank)
    if use_cluster_hw:
        st.caption("Reproducibility check: these hardware-counter runs compared with the earlier throughput-only runs of the same "
                   "configurations on the same cluster (no perf). A throughput ratio near 1 and high ranking agreement mean perf did "
                   "not change the results.")
    if not s["matched_configurations"]:
        st.info("No configuration in this upload matches the cluster reference "
                "(same algorithm, size, workload, update rate and thread count).")
    else:
        c = st.columns(4)
        c[0].metric("Matched configurations", f"{s['matched_configurations']:,}")
        c[1].metric("Your throughput ÷ cluster (median)", f"{s['median_throughput_ratio']:.2f}×")
        c[2].metric("Ranking agreement (median)", f"{s['median_rank_correlation']:.2f}")
        c[3].metric("Same fastest algorithm", f"{s['same_best_share_percent']:.0f} %")
        st.caption("Raw throughput differs between machines, so the meaningful comparison is the shape of the speedup "
                   "curves and the algorithm ranking. Ranking agreement is a rank correlation: 1 = identical order.")
        ms = m[(m["initial_size"] == size) & (m["workload"] == workload) & (m["update_rate"] == update)]
        st.subheader(f"Speedup: your run vs. cluster, {cond_label}")
        if len(ms):
            st.plotly_chart(charts.versus_reference(ms), width="stretch")
        else:
            st.info("The cluster reference has no runs for the condition selected in the sidebar.")
        st.subheader("Where the fastest algorithm differs")
        diff = rank[~rank["same_best"]].drop(columns="same_best")
        st.dataframe(diff.assign(workload=diff["workload"].map(wl)).round(2), width="stretch", hide_index=True)

# ---------------------------------------------------------------- findings
with tabs[5]:
    st.caption("Rule-based indicators computed from your numbers by fixed rules (not AI). They show where a bottleneck is likely; "
               "confirming the cause needs profiling (`perf record`) and the source code.")
    icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}
    fs = found
    if not fs:
        st.success("No rule was triggered.")
    for f in fs:
        with st.expander(f"{icon[f['severity']]} {f['algorithm']}: {f['title']}", expanded=f["severity"] == "high"):
            st.markdown(f"**Evidence:** {f['evidence']}")
            st.markdown(f"**Likely explanation:** {f['likely']}")
            if f["algorithm"] in catalog.ALGORITHMS:
                a = catalog.ALGORITHMS[f["algorithm"]]
                st.markdown(f"**How {f['algorithm']} synchronises:** {a['lock_scope']}. {a['update']}")
    st.subheader("Fastest algorithm per condition")
    st.dataframe(rules.recommendations(agg), width="stretch", hide_index=True)
    st.caption("Measured on this upload at its highest thread count. Algorithms within 5 % of the fastest are listed as alternatives.")

# ---------------------------------------------------------------- tables
with tabs[6]:
    st.subheader("Per-configuration summary")
    st.dataframe(agg.round(4), width="stretch", hide_index=True)
    st.download_button("Download summary CSV", agg.to_csv(index=False).encode(), "summary.csv", "text/csv")

# ---------------------------------------------------------------- algorithms
with tabs[7]:
    st.caption(f"Properties verified line by line in the ASCYLIB-Cpp source ({algo_properties.REPO}). "
               "Each row links to the functions and line ranges that support it. The same properties are model features (Model B).")
    st.dataframe(pd.DataFrame(algo_properties.table_rows()), width="stretch", hide_index=True)
    st.markdown("**Binary features used by the model**")
    st.dataframe(pd.DataFrame([{"Feature": f, "Definition": d, **{a: algo_properties.P[a]["features"][f] for a in algo_properties.ALGORITHMS}}
                               for f, d in algo_properties.FEATURES.items()]), width="stretch", hide_index=True)
    for k, p in algo_properties.P.items():
        with st.expander(f"{k}: evidence in `{p['file']}`"):
            st.markdown("\n".join(f"- lines **{ln}**: {what}" for what, ln in p["evidence"]))
            if k in catalog.ALGORITHMS:
                st.caption("What to expect: " + catalog.ALGORITHMS[k]["expect"])
    st.caption("Build assumptions (verified): GC := 1 (Makefile:23) routes memory through ssmem; per-node locks default to TAS spinlocks "
               "on Linux (comp_flags.mk:57-58), acquired with a CAS loop (include/lock_if.h:131). A build with another LOCK= setting "
               "changes the lock implementation, not these properties.")

# ---------------------------------------------------------------- system
with tabs[8]:
    st.subheader("Machines behind the bundled data")
    hwj = cluster_hardware()
    st.markdown("**PARAM Ananta compute nodes (from lscpu)**")
    st.dataframe(pd.DataFrame([{"Node": n, "Processor": i["model"], "Logical CPUs": i["logical_cpus"], "Physical cores": i["physical_cores"],
                                "Sockets": i["sockets"], "Threads per core": i["threads_per_core"], "NUMA nodes": i["numa_nodes"],
                                "NUMA CPU sets": "; ".join(f"{k}: {v}" for k, v in i["numa_cpus"].items()),
                                "L1d per core": f"{i['l1d_kb_per_core']} KB", "L2 per core": f"{i['l2_kb_per_core'] // 1024} MB",
                                "L3 per socket": f"{i['l3_kb_per_socket'] // 1024} MB"} for n, i in hwj["nodes"].items()]),
                 width="stretch", hide_index=True)
    st.caption(" ".join(hwj["notes"]))
    runs = cluster_hardware()["runs"]
    st.dataframe(pd.DataFrame([{"Algorithm": a, "Job": r["job_id"], "Node": r["node"], "Thread pinning": r["affinity"]} for a, r in runs.items()]),
                 width="stretch", hide_index=True)
    st.markdown("**Laptop**")
    lap = catalog.MACHINES["Laptop sample"]
    st.table(pd.DataFrame({"Property": list(lap), "Value": list(lap.values())}).set_index("Property"))
    st.subheader("Your machine")
    st.caption("Run `lscpu` in the terminal where you ran the benchmark and paste the whole output here.")
    pasted = st.text_area("lscpu output", height=180, key="lscpu_text")
    if pasted.strip():
        info = catalog.parse_lscpu(pasted)
        shown = {k: v for k, v in info.items() if not k.startswith("_")}
        if not shown:
            st.warning("No recognisable lscpu lines found. Paste the output exactly as the terminal printed it.")
        else:
            if info["_physical_cores"]:
                shown["Physical cores (computed)"] = info["_physical_cores"]
            st.table(pd.DataFrame({"Property": list(shown), "Value": [str(v) for v in shown.values()]}).set_index("Property"))
            if info["_logical_cpus"]:
                if st.session_state.get("logical_cpus") != info["_logical_cpus"]:
                    st.session_state["logical_cpus"] = info["_logical_cpus"]
                    st.rerun()
                over = [t for t in ov["threads"] if t > info["_logical_cpus"]]
                if over:
                    st.warning(f"Thread counts {', '.join(map(str, over))} exceed the {info['_logical_cpus']} logical CPUs: "
                               "those runs are oversubscribed, so a drop in throughput there is expected.")
                elif info["_physical_cores"] and any(t > info["_physical_cores"] for t in ov["threads"]):
                    st.info(f"Thread counts above {info['_physical_cores']} share physical cores (SMT), "
                            "so speedup beyond that point is normally less than linear.")
                else:
                    st.success("Every thread count in this upload fits within the physical cores.")

# ---------------------------------------------------------------- collect data
with tabs[9]:
    st.subheader("How a benchmark run becomes a CSV row")
    st.markdown(
        "1. The script loops over every combination of algorithm, size, workload, update rate, thread count and repetition.\n"
        "2. For each one it runs ASCYLIB's `bin/test_search` and saves the output to a log file.\n"
        "3. The benchmark prints its throughput as a line starting with `#Mops`; the script reads that number with `awk`.\n"
        "4. With `perf stat` wrapped around the run, the hardware counters are read from perf's output as well.\n"
        "5. One line is appended to the CSV. That CSV is what you upload here."
    )
    st.subheader("The benchmark command")
    st.code("./bin/test_search -a LL_LAZY -n 8 -i 1024 -r 2048 -u 40 -w 0 -d 4000", language="bash")
    st.table(pd.DataFrame(catalog.BENCH_FLAGS, columns=["Flag", "Meaning", "Details"]).set_index("Flag"))
    st.subheader("Hardware counters with perf")
    st.code("perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses,"
            "context-switches,cpu-migrations \\\n    ./bin/test_search -a LL_LAZY -n 8 -i 1024 -r 2048 -u 40 -w 0 -d 4000", language="bash")
    st.table(pd.DataFrame(catalog.PERF_EVENTS, columns=["Event", "What it counts"]).set_index("Event"))
    st.caption("Other commands used: `lscpu` for processor and cache details; on the cluster, "
               "`srun --cpus-per-task=N --cpu-bind=cores` to give each run N pinned cores.")

    st.subheader("Scripts used for the bundled data")
    described = [
        ("cluster/run_perf_experiment.sh", "Cluster (SLURM) with perf stat. Template for the hardware-counter dataset: every configuration "
         "is run under perf and the counters are written to the CSV. Resumable."),
        ("cluster/run_full_experiment.sh", "Cluster (SLURM). Throughput-only runs of the same 1,512 configurations (used by the "
         "reproducibility check and for training the throughput model)."),
        ("laptop/collect_scalability.sh", "Laptop. One algorithm and one list size per call, 7 thread counts, with perf counters."),
        ("laptop/collect_update_rates.sh", "Laptop. Update-rate sweep at size 1024, with perf counters."),
        ("laptop/collect_perf.sh", "Laptop. First prototype: a single configuration with perf counters."),
    ]
    for rel, text in described:
        path = Path(__file__).parent / "scripts" / rel
        if path.exists():
            with st.expander(rel):
                st.write(text)
                st.download_button("Download", path.read_bytes(), path.name, "text/x-shellscript", key="dl_" + rel)
                st.code(path.read_text(), language="bash")

    st.subheader("Generate a collection script for another machine")
    st.caption("Choose what to measure. The script runs on any Linux machine with ASCYLIB-Cpp built "
               "(no SLURM needed) and writes a CSV this page reads directly.")
    c1, c2 = st.columns(2)
    g_alg = c1.multiselect("Algorithms", list(catalog.ALGORITHMS), default=list(catalog.ALGORITHMS))
    g_size = c1.multiselect("Initial sizes", [64, 256, 1024, 4096, 8192], default=[64, 1024, 8192])
    g_thr = c1.text_input("Thread counts (comma-separated)", "1,2,4,8,16")
    g_wl = c2.multiselect("Workloads", [0, 2], default=[0, 2], format_func=wl)
    g_upd = c2.multiselect("Update rates (%)", [0, 1, 10, 20, 40, 50, 80, 100], default=[0, 10, 40, 80])
    g_rep = c2.number_input("Repetitions", 1, 10, 3)
    g_dur = c2.number_input("Duration per run (ms)", 500, 60000, 4000, 500)
    g_perf = st.checkbox("Collect hardware counters with perf stat", value=True)
    g_ext = st.checkbox("Also collect extended events (ref-cycles, page faults, L1 and LLC loads/misses)", value=False, disabled=not g_perf,
                        help="Availability depends on the CPU and on virtualisation; missing events are left empty.")
    try:
        thr = sorted({int(t) for t in g_thr.replace(" ", "").split(",") if t})
    except ValueError:
        thr = []
    if not (g_alg and g_size and thr and g_wl and g_upd):
        st.warning("Choose at least one value for every setting; thread counts must be whole numbers.")
    else:
        runs = len(g_alg) * len(g_size) * len(thr) * len(g_wl) * len(g_upd) * int(g_rep)
        st.write(f"**{runs:,} runs**, about **{runs * g_dur / 1000 / 60:.0f} minutes** of benchmark time plus start-up for each run.")
        script = scriptgen.generate(g_alg, g_size, thr, g_wl, g_upd, int(g_rep), int(g_dur), g_perf, extended=g_ext and g_perf)
        st.download_button("Download collect_benchmark.sh", script.encode(), "collect_benchmark.sh", "text/x-shellscript")
        with st.expander("Show the script"):
            st.code(script, language="bash")

# ---------------------------------------------------------------- ML, AI, report
system_info = catalog.parse_lscpu(st.session_state.get("lscpu_text", "")) if st.session_state.get("lscpu_text", "").strip() else None
if system_info is None and use_sample:
    system_info = {k: v for k, v in catalog.MACHINES["Laptop sample"].items()}
elif system_info is None and use_cluster_hw:
    n1 = cluster_hardware()["nodes"]["node1"]
    system_info = {"System": "PARAM Ananta, IIT Gandhinagar (node1 and node2, identical processors)", "Processor": n1["model"],
                   "CPUs": f"{n1['sockets']} sockets x {n1['cores_per_socket']} cores x {n1['threads_per_core']} threads = {n1['logical_cpus']} logical CPUs",
                   "NUMA": f"{n1['numa_nodes']} nodes ({'; '.join(f'{k}: {v}' for k, v in n1['numa_cpus'].items())})",
                   "Caches": f"L1d {n1['l1d_kb_per_core']} KB and L2 {n1['l2_kb_per_core'] // 1024} MB per core, L3 {n1['l3_kb_per_socket'] // 1024} MB per socket",
                   "Observed clock": "about 4.1 GHz per busy core (cycles per thread per second)",
                   "Thread pinning": "srun --cpu-bind=cores" + ("; LL_COUPLING hardware runs built with -DNO_SET_CPU" if use_cluster_hw else "")}
ctx = {"df": df, "agg": agg, "report": report, "ov": ov, "ref": ref, "sel": sel, "size": size, "workload": workload,
       "update": update, "cond_label": cond_label, "is_reference": use_reference, "source_name": source_name,
       "data_id": hash(tuple((n, len(b)) for n, b in files)), "system": system_info, "findings": found}
with sections[1]:
    ml_view.render(ctx)
with sections[2]:
    ai_view.render(ctx)
with sections[3]:
    report_view.render(ctx)
