"""Reference information shown in the app: algorithm properties, benchmark commands, machines.

Algorithm properties were read from the ASCYLIB-Cpp source (src/algorithms/linkedlist_*.h,
commit 3735119). The same table is the starting point for source-code features in the model.
"""
from __future__ import annotations

import re

ALGORITHMS = {
    "LL_LAZY": {
        "name": "Lazy list",
        "source": "linkedlist_lazy.h",
        "progress": "Lock-based",
        "lock_scope": "One lock per node",
        "search": "Traverses without taking any lock; checks the node's deleted mark.",
        "update": "Traverses without locks, then locks the predecessor (and the node, for remove), "
                  "validates that neither is marked and they are still adjacent, otherwise retries.",
        "deletion": "Logical (mark flag) then physical unlink.",
        "expect": "Scales well for reads and for updates in different parts of the list.",
    },
    "LL_COUPLING": {
        "name": "Hand-over-hand (lock-coupling) list",
        "source": "linkedlist_coupling.h",
        "progress": "Lock-based",
        "lock_scope": "One lock per node, taken hand over hand from the head",
        "search": "Locks the head and then each node in turn while walking the list. Searches take locks too.",
        "update": "Same hand-over-hand walk; holds two adjacent locks at the point of change.",
        "deletion": "Physical unlink while holding both locks, then immediate free(); inserts allocate with aligned_alloc, bypassing the ssmem allocator.",
        "expect": "Every operation starts by locking the head, so threads queue behind each other "
                  "and cannot overtake. Little or no scaling.",
    },
    "LL_HARRIS_OPT": {
        "name": "Harris lock-free list (optimised)",
        "source": "linkedlist_harris_opt.h",
        "progress": "Lock-free",
        "lock_scope": "No locks; compare-and-swap (CAS) on next pointers",
        "search": "Read-only search (harris_find) traverses without CAS or locks and skips marked nodes. The internal list_search used by insert and remove unlinks marked nodes it passes (helping).",
        "update": "Insert is one CAS on the predecessor's next pointer. Remove first marks the node's "
                  "next pointer with a CAS, then unlinks it with a second CAS. A failed CAS retries.",
        "deletion": "Logical (mark bit in the next pointer) then physical unlink.",
        "expect": "Scales well; under heavy updates CAS failures cause retries.",
    },
    "LL_OPTIK_GL": {
        "name": "OPTIK list with a global lock",
        "source": "linkedlist_optik_gl.h",
        "progress": "Lock-based (optimistic, versioned)",
        "lock_scope": "One version lock for the whole list",
        "search": "Traverses without taking the lock.",
        "update": "Reads the list's version, traverses without the lock, then tries to lock only if the "
                  "version is unchanged. Any update anywhere in the list changes the version and forces a restart.",
        "deletion": "Physical unlink under the global lock.",
        "expect": "Reads scale. Updates are serialised and invalidate each other, so throughput "
                  "falls sharply as the update rate or thread count rises.",
    },
    "LL_OPTIK": {
        "name": "OPTIK list with fine-grained locks",
        "source": "linkedlist_optik.h",
        "progress": "Lock-based (optimistic, versioned)",
        "lock_scope": "One version lock per node",
        "search": "Traverses without taking any lock.",
        "update": "Records the predecessor's version while traversing, then tries to lock it only if the "
                  "version is unchanged (remove also locks the node). A changed version restarts the operation.",
        "deletion": "Physical unlink; the removed node's version lock is left held, so later updates on it fail validation and restart (no separate mark).",
        "expect": "Scales well; only updates touching the same nodes conflict.",
    },
    "LL_PUGH": {
        "name": "Pugh list",
        "source": "linkedlist_pugh.h",
        "progress": "Lock-based",
        "lock_scope": "One lock per node",
        "search": "Traverses without taking any lock.",
        "update": "Finds the position without locks, locks the predecessor, then re-checks and moves "
                  "forward under the lock if the list changed. Remove also locks the node being removed.",
        "deletion": "Physical unlink while holding both locks.",
        "expect": "Scales well for reads and for updates in different parts of the list.",
    },
}

BENCH_FLAGS = [
    ("-a", "algorithm", "Which data structure to run, for example LL_LAZY."),
    ("-n", "threads", "Number of threads."),
    ("-i", "initial size", "Number of elements inserted before the test starts."),
    ("-r", "range", "Keys are drawn from 0 to range − 1. The scripts use range = 2 × initial size, "
                    "so the list stays about half full."),
    ("-u", "update rate", "Percentage of operations that are updates, split between inserts and removes. "
                          "The rest are searches."),
    ("-w", "workload", "0 = uniform keys. 2 = skewed keys (Zipf distribution, alpha 0.9), "
                       "so a few keys are requested far more often."),
    ("-d", "duration", "Test duration in milliseconds."),
]

PERF_EVENTS = [
    ("cycles", "CPU clock cycles spent."),
    ("instructions", "Instructions executed. instructions ÷ cycles = IPC."),
    ("cache-references", "Cache accesses counted by the processor."),
    ("cache-misses", "Cache accesses that missed."),
    ("branches", "Branch instructions executed."),
    ("branch-misses", "Branches the processor predicted wrongly."),
    ("context-switches", "Times a thread was taken off a CPU by the operating system."),
    ("cpu-migrations", "Times a thread was moved to a different CPU."),
]

MACHINES = {
    "Cluster reference": {
        "System": "Param Ananta HPC cluster, IIT Gandhinagar (node2)",
        "CPUs used": "32 requested per job through SLURM; each run pinned to cores with srun --cpu-bind=cores",
        "Thread counts": "1, 2, 4, 8, 16, 24, 32",
        "Processor model and caches": "Intel Xeon Gold 6548Y+, 2 x 32 cores x 2 threads, 2 NUMA nodes; L2 2 MB/core, L3 60 MB/socket (see table above)",
        "Hardware counters": "Collected separately: data/cluster_hw (cpu, cache and branch groups, six algorithms)",
    },
    "Laptop sample": {
        "System": "AMD Ryzen 7 5700U, Windows with WSL2 Ubuntu",
        "CPUs": "8 physical cores, 2 threads per core, 16 logical CPUs, 1 socket, 1 NUMA node",
        "Thread counts": "1, 2, 4, 8, 12, 16, 18 (18 exceeds the 16 logical CPUs on purpose)",
        "Caches (as lscpu reports under WSL2)": "L1d 256 KiB, L1i 256 KiB, L2 4 MiB, L3 4 MiB",
        "Thread pinning": "Off; the operating system places the threads",
        "Hardware counters": "perf stat, user-mode events only",
    },
}

_LSCPU_KEYS = [
    "Architecture", "Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)",
    "NUMA node(s)", "CPU max MHz", "L1d cache", "L1i cache", "L2 cache", "L3 cache", "Hypervisor vendor",
]


def parse_lscpu(text: str) -> dict:
    """Pick the useful lines out of pasted `lscpu` output and work out core counts."""
    found = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = (p.strip() for p in line.split(":", 1))
        if key in _LSCPU_KEYS and key not in found and value:
            found[key] = value

    def num(k):
        m = re.match(r"\d+", found.get(k, ""))
        return int(m.group()) if m else None

    logical = num("CPU(s)")
    cores, sockets = num("Core(s) per socket"), num("Socket(s)")
    info = {k: found[k] for k in _LSCPU_KEYS if k in found}
    info["_logical_cpus"] = logical
    info["_physical_cores"] = cores * sockets if cores and sockets else None
    return info


# Status of each hardware measurement in this tool. "Tested" means exercised with real collected data.
METRIC_STATUS = [
    ("cycles, instructions, IPC", "perf stat", "Implemented, tested on laptop and cluster data", "Cluster: cpu measurement group"),
    ("cache-references, cache-misses", "perf stat", "Implemented, tested on laptop and cluster data", "Last-level cache on the cluster's Xeon; cache measurement group"),
    ("branches, branch-misses", "perf stat", "Implemented, tested on laptop and cluster data", "Cluster: branch measurement group"),
    ("context-switches, cpu-migrations", "perf stat", "Implemented; laptop values are all zero", "Software events are not counted with user-mode-only (:u) collection"),
    ("ref-cycles", "perf stat", "Implemented, untested (no data yet)", "Often unavailable in VMs and under WSL2"),
    ("page-faults", "perf stat", "Implemented, untested (no data yet)", ""),
    ("L1-dcache / LLC loads and misses", "perf stat", "Implemented, untested (no data yet)", "Event availability varies by CPU"),
    ("memory loads / stores", "PMU collector", "Implemented, untested (no data yet)", "Needs CPU-specific raw events"),
    ("Top-Down (retiring, bad speculation, front-end, back-end)", "perf stat --topdown / PMU collector", "Implemented, untested (no data yet)", "Intel-specific; needs topdown_* columns"),
    ("Function-level hotspots", "perf record + perf report --stdio", "Parser implemented, tested on sample text only", "Passed to the language model as evidence"),
    ("Memory-controller / uncore, NUMA traffic", "uncore PMU", "Planned, not implemented", "Usually needs root or perf_event_paranoid <= 0 on the cluster"),
]


def metric_status(report: dict | None = None):
    import pandas as pd
    present = set(report.get("counters", [])) if report else set()
    rows = []
    for name, source, status, note in METRIC_STATUS:
        cols = {"cycles, instructions, IPC": ["cycles", "instructions"], "cache-references, cache-misses": ["cache_references", "cache_misses"],
                "branches, branch-misses": ["branches", "branch_misses"], "context-switches, cpu-migrations": ["context_switches", "cpu_migrations"],
                "ref-cycles": ["ref_cycles"], "page-faults": ["page_faults"],
                "L1-dcache / LLC loads and misses": ["l1d_loads", "l1d_load_misses", "llc_loads", "llc_load_misses"],
                "memory loads / stores": ["mem_loads", "mem_stores"],
                "Top-Down (retiring, bad speculation, front-end, back-end)": ["topdown_retiring", "topdown_bad_spec", "topdown_fe_bound", "topdown_be_bound"]}.get(name, [])
        rows.append({"Metric": name, "Collected with": source, "Status in this tool": status,
                     "In this upload": ("yes" if cols and any(c in present for c in cols) else "no") if cols else "n/a", "Note": note})
    return pd.DataFrame(rows)
