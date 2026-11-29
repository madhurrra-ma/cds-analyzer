# Cluster hardware-counter data: quality report

Data: six CSV files from PARAM Ananta (`data/cluster_hw/raw/`, final dataset `data/processed/cluster_hw_measurements.csv`) plus `lscpu` output from each node.
LL_COUPLING was rerun (job 7848) after the first run (job 7789) was found to be anomalous; see section 3.
Checked against the existing throughput dataset `data/reference_cluster.csv`.

## 1. How the data is organised

- One file per algorithm, 2,268 rows each, 13,608 rows in total, 20 columns, identical schema in all files.
- Long format: every configuration was run **three separate times per repetition**, once per measurement group:

| measurement_group | counter_1 | counter_2 |
|---|---|---|
| cpu | cycles | instructions |
| cache | cache-references | cache-misses |
| branch | branches | branch-misses |

- Grid: 3 list sizes × 7 thread counts × 2 workloads × 6 update rates = 252 configurations per algorithm,
  1,512 in total, × 3 repetitions × 3 groups. Every configuration has exactly 9 rows. Nothing is missing.
- Every row also records its own throughput (`mops`), so there are 9 throughput measurements per configuration.
- Machines: Intel Xeon Gold 6548Y+, 2 sockets × 32 cores × 2 threads = 128 logical CPUs, 2 NUMA nodes,
  L1d 48 KB and L2 2 MB per core, L3 60 MB per socket. LL_COUPLING (both runs) and LL_LAZY ran on node2, the other four on node1;
  both nodes report the same processor and caches.

## 2. Validation results

| Check | Result |
|---|---|
| Missing values | none |
| Non-numeric counters | none |
| Duplicate rows | none |
| Exit codes | all 0 |
| `range` = 2 × `initial_size` | true for every row |
| Event names match their group | true for every row |
| Counter multiplexing (`perf_min_running_percent`) | 100 % in every row: counts are exact, not estimated |
| cache-misses ≤ cache-references, branch-misses ≤ branches | true for every row |
| Configurations shared with the throughput dataset | 1,512 of 1,512 |
| Throughput = 0 | none in the final files (931 rows in the superseded LL_COUPLING run; see section 3) |

Repeatability (coefficient of variation across the three repetitions, median over configurations):

| Quantity | Median CV | Worst CV |
|---|---|---|
| Throughput | 2.3 % | — |
| cycles / instructions | 0.2 % / 1.8 % | 20 % / 58 % |
| branches / branch-misses | 1.9 % / 2.5 % | 38 % / 75 % |
| cache-references / cache-misses | 5.2 % / 16.5 % | 168 % / 164 % |

Cache counts are the noisiest by far; analyse them as averages of the three repetitions, never single runs.

## 3. The LL_COUPLING anomaly: resolved by a rerun

The first LL_COUPLING run (job 7789) collapsed at two or more threads: 931 rows reported 0 Mops/s, and cycles per thread per
second fell to about 2 GHz, meaning its threads were not all running at once. That file is kept unchanged in
`data/cluster_hw/raw/original_upload/` and is replaced when the final dataset is built (see `docs/HW_DATASET.md`).

The recovery run (job 7848, node2) is clean:

| Check | Result |
|---|---|
| Rows, configurations, groups | 2,268 rows, 252 configurations × 3 repetitions × 3 groups, complete |
| Missing values, duplicates, exit codes, multiplexing | none, none, all 0, 100 % running |
| Throughput = 0 | none (minimum 0.001 Mops/s) |
| Cycles per thread per second | 4.08 to 4.10 GHz at every thread count, like the other algorithms |
| Throughput vs reference, 1 to 16 threads | median ratio 0.88 to 1.04 |
| Throughput vs reference, overall | median 0.983; 24 of 252 configurations outside 0.67–1.5× |

So the collapse belonged to that run, not to LL_COUPLING or to perf. The likely cause was CPU allocation or node sharing
during job 7789; with the data available this cannot be confirmed further.

**Differences at 24 and 32 threads are noise in both datasets, not a data error.** LL_COUPLING is unstable there: runs of the
same configuration differ by a median factor of 1.5 to 2.3, in both the reference and the new run (median CV 42 % and 23 %
in the reference, 21 % and 16 % in the new data, against about 1 % at 16 threads or fewer). For example, size 1024 at 32
threads and 100 % updates gave 0.013, 0.014 and 0.195 Mops/s in the reference, and 0.23 to 0.48 in the new run. Treat
LL_COUPLING above 16 threads as an unstable regime: report the spread, not a single value.

All six algorithms are now usable: 1,512 configurations, 13,608 rows, no zero throughput.

## 4. Things to keep in mind when interpreting

- **Each group is a different run.** Cycles and cache misses of a configuration were not measured in the same execution.
  Ratios within a group (IPC, miss rates, per-operation counts using that row's own throughput) are exact per run; ratios
  across groups (for example cache misses per instruction) are valid only between configuration averages.
- **Counters cover the whole process**, including building the list, so per-operation values are slightly high.
- **"cache-references" and "cache-misses" are last-level-cache events** on this processor, not L1.
- **The whole list fits in L2.** 8,192 nodes × 64 bytes = 512 KB, well below 2 MB of L2 per core. Last-level misses here are
  therefore mostly coherence traffic between cores (other threads writing the same nodes or locks), not capacity misses.
  This is important for the explanation: a rise in misses with threads points to sharing, not to the list being too big.
- **Totals scale with work done.** Size 64 shows the most cache references in total only because it completes far more
  operations; compare per-operation values, not totals.

## 5. Integrating with the throughput dataset

Join key: `algorithm, initial_size, threads, workload, update_rate` (all 1,512 match). Do not join on `rep`: repetition 1
of the cpu group and repetition 1 of the cache group are different runs.

Steps:

1. Per row, compute group-internal metrics using that row's own throughput: cycles/op, instructions/op and IPC (cpu);
   LLC references/op, LLC misses/op and LLC miss rate (cache); branches/op, branch misses/op and branch miss rate (branch).
   Operations per run = mops × 10⁶ × 4 s.
2. Average the three repetitions per configuration and group (mean and standard deviation, so noise stays visible).
3. Pivot to one row per configuration and merge with the reference throughput. Add a flag for configurations whose
   repetitions vary by more than 10 % (mainly LL_COUPLING above 16 threads).
4. Keep the reference throughput as the target. The perf-run throughput is kept as a cross-check column.

What this enables, using the parts of the app that already exist:

| Use | How |
|---|---|
| Hardware tab with cluster data | IPC, LLC misses/op, branch misses/op and miss rates by thread count, size and update rate |
| Scaling decomposition | Growth of cycles/op split into extra instructions (retries, spinning) and lower IPC (stalls) |
| Rule-based findings | The existing cache-miss and IPC rules, now on cluster data |
| AI explanation evidence | Cluster counters as MEASURED items next to throughput, SHAP and verified properties |
| ML, later | Counters as **targets** (predict IPC or misses/op for an untested configuration) and for unsupervised grouping into regimes. Not as inputs for throughput prediction: they are measured in the same run, so they do not exist for an untested configuration |

## 6. Summary

The data is complete and exact (no multiplexing), and all six algorithms are consistent with the existing throughput dataset
after LL_COUPLING was rerun. LL_COUPLING above 16 threads is unstable in both datasets. Cache counters are noisy and should be
used as averages. Final dataset: `data/processed/cluster_hw_measurements.csv`.
