# PARAM Ananta hardware-counter dataset: layout, build and ML-ready schema

## Where things are

| Path | Content | Edited by the tool? |
|---|---|---|
| `data/cluster_hw/raw/original_upload/` | The six CSVs and six `lscpu` files exactly as first received (includes the anomalous LL_COUPLING job 7789) | Never (read-only) |
| `data/cluster_hw/raw/coupling_recovery_job7848/` | The recovered LL_COUPLING CSV exactly as received (job 7848, `-DNO_SET_CPU`) | Never (read-only) |
| `data/cluster_hw/manifest.json` | Base files, the LL_COUPLING replacement, run metadata, expected counts | By hand only |
| `data/processed/cluster_hw_measurements.csv` | Final dataset: 13,608 rows, original 20 columns + `source_file`, `source_kind`, `source_sha256` | Rebuilt by `python -m cds.hwdata` |
| `data/processed/cluster_hw_hardware.json` | Per-node hardware from `lscpu`, per-algorithm run metadata | Rebuilt |
| `data/processed/cluster_hw_ml_table.csv` | One row per configuration (1,512 rows), prepared for a later hardware-aware model | Rebuilt |

Rebuild and validate:

```bash
python -m cds.hwdata
```

## How LL_COUPLING was replaced

`cds/hwdata.py` reads the six base files, removes **every** LL_COUPLING row (2,268 rows, job 7789), adds the 2,268
rows of the recovery file (job 7848), sorts by the measurement key and validates. Nothing is appended to the old data,
and the five other algorithms are taken unchanged (a test compares them cell by cell with the raw files).

Measurement key: `algorithm, initial_size, threads, workload, update_rate, rep, measurement_group`.

Validation (all must pass, otherwise the build stops): 6 algorithms; 2,268 records each; 13,608 in total; 4,536
algorithm/configuration/repetition combinations; 1,512 configurations; no duplicate keys; 3 groups × 3 repetitions per
configuration; events match their group; exit codes 0; no missing values; throughput and counters > 0;
misses ≤ references; no counter multiplexing; range = 2 × size; complete parameter grid.

## Separate executions per measurement group

cpu, cache and branch were collected in separate runs. Everywhere in the tool:

- each row keeps its own throughput;
- the loader turns `event_1/counter_1, event_2/counter_2` into counter columns on the same row, and leaves the other
  groups' columns empty for that row;
- per-operation metrics divide a counter by the mean throughput of **its own group's** runs;
- ratios (IPC, cache miss rate, branch miss rate) are formed only within a group;
- configuration throughput (`mops`) is the mean of all nine runs; the per-group means are kept for comparison.

## ML-ready table (`cluster_hw_ml_table.csv`)

No model is trained on it yet. Columns:

| Group | Columns |
|---|---|
| Inputs | `algorithm, initial_size, threads, workload, update_rate` |
| Throughput | `mops_all_runs`, `mops_all_runs_sd`, `runs` (9), `mops_cv_percent`, `speedup`, `mops_cpu_runs`, `mops_cache_runs`, `mops_branch_runs` (+ `_sd`) |
| cpu group | `cycles`, `instructions`, `cycles_per_op`, `instructions_per_op`, `ipc` (+ `_sd`) |
| cache group | `cache_references`, `cache_misses`, `cache_references_per_op`, `cache_misses_per_op`, `cache_miss_rate` (+ `_sd`) |
| branch group | `branches`, `branch_misses`, `branches_per_op`, `branch_misses_per_op`, `branch_miss_rate` (+ `_sd`) |
| Derived | `cycles_per_thread_ghz` (cycles ÷ threads ÷ 4 s: a check that threads ran concurrently) |
| Run context | `node`, `job_id`, `affinity_note` |
| Hardware context | `hw_model`, `hw_logical_cpus`, `hw_physical_cores`, `hw_sockets`, `hw_numa_nodes`, `hw_threads_per_core`, `hw_l1d_kb_per_core`, `hw_l2_kb_per_core`, `hw_l3_kb_per_socket` |
| Relations to hardware | `oversubscribed` (threads > logical CPUs), `exceeds_one_socket_cores`, `list_bytes_est` (size × 64 B), `list_fits_in_l2` |

Values are mean of the three repetitions within the group; `_sd` columns are the per-run standard deviation.
The website computes the same metrics with the same estimator; a test checks they agree to 1e-9.

Intended later uses, consistent with the earlier leakage analysis:

- **Counters as targets**: predict IPC, cache misses per operation or branch misses per operation for an untested
  configuration.
- **Unsupervised regimes**: group configurations by counter profile.
- **Hardware columns as inputs** once data from a second machine exists. On one cluster they are constant, so a model
  cannot learn anything from them yet.
- Counters should **not** be inputs for throughput prediction: they exist only after the run.

## Known limitations

- LL_COUPLING was built with `-DNO_SET_CPU`, the other five with the default build. Thread placement may differ
  between LL_COUPLING and the others.
- LL_COUPLING above 16 threads is unstable (repetitions differ by about 2×) in both this and the reference dataset.
- LL_COUPLING and LL_LAZY ran on node2, the rest on node1 (same processor and caches).
- Hardware columns are constant on this cluster.
