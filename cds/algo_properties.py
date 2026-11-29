"""Algorithmic properties of the six ASCYLIB-Cpp linked lists, verified line by line in the source.

Source: https://github.com/LPD-EPFL/ASCYLIB-Cpp, commit 3735119 (2016-07-30). Paths are relative to the
repository root. Build assumptions, also verified in the source:
  * GC := 1 by default (Makefile:23), which compiles allocation and release through the ssmem allocator
    (src/aux/ll_*.h, `#if GC==1` branches).
  * Per-node locks are TAS spinlocks by default on Linux (comp_flags.mk:57-58 `LOCK ?= TAS`); TAS acquire is a
    compare-and-swap loop (include/lock_if.h:131 `CAS_UTYPE(l, TAS_FREE, TAS_LCKD)`). A build with a different
    LOCK= setting changes the lock implementation but not the properties below.
  * OPTIK version locks are acquired with a 64-bit CAS that also checks the version (include/optik.h:219-238).
  * ssmem reclaims freed memory only after every thread has advanced its timestamp (an epoch-like scheme,
    external/include/ssmem.h:58-70, SSMEM_TS_INCR_ON_FREE). No hazard pointers or RCU are used by any list.

Every binary feature used by the model is listed in FEATURES with its definition; every value has evidence.
"""
from __future__ import annotations

REPO = "LPD-EPFL/ASCYLIB-Cpp @ 3735119"

# Binary features given to the model (1 = property present). Definitions are fixed before any experiment.
FEATURES = {
    "lock_free": "No locks on any path; updates use CAS on next pointers.",
    "global_sync": "A single synchronization word serialises every update in the list.",
    "search_locks": "The read-only search acquires locks.",
    "optimistic_traversal": "Updates locate their position without holding any lock, then synchronise.",
    "version_validation": "Validation compares a version number recorded during traversal.",
    "restart_on_conflict": "A failed validation or CAS restarts the operation from the head.",
    "logical_delete": "Removal first marks the node (flag or pointer bit) before unlinking it.",
    "helping": "Operations finish other threads' pending removals.",
    "deferred_reclamation": "Removed nodes go to the ssmem allocator, which delays reuse until it is safe.",
}

P = {}

P["LL_LAZY"] = dict(
    file="src/algorithms/linkedlist_lazy.h",
    mechanism="Lock-based, optimistic traversal with validation (lazy list)",
    cas="Only inside lock acquisition (TAS lock)",
    locks="Per-node lock: insert locks pred; remove locks pred and curr",
    validation="Yes: parse_validate checks both nodes unmarked and still adjacent",
    reclamation="ssmem (deferred, timestamp-based)",
    deletion="Logical (marked = 1) then physical unlink, under both locks",
    retry="Yes: do/while loop re-traverses from head when validation fails",
    evidence=[
        ("search(): wait-free traversal, no lock, checks mark", "61-75"),
        ("parse_validate(): !pred->marked && !curr->marked && pred->next == curr", "25-29"),
        ("insert(): unlocked traversal, LOCK(pred), validate, retry loop", "76-116"),
        ("remove(): LOCK(pred), LOCK(curr), validate, curr->marked = 1, unlink", "118-160"),
        ("remove(): ll_marked_release(curr) -> ssmem_free (src/aux/ll_marked.h:89-94)", "149"),
    ],
    features=dict(lock_free=0, global_sync=0, search_locks=0, optimistic_traversal=1, version_validation=0,
                  restart_on_conflict=1, logical_delete=1, helping=0, deferred_reclamation=1),
)

P["LL_COUPLING"] = dict(
    file="src/algorithms/linkedlist_coupling.h",
    mechanism="Lock-based, hand-over-hand (lock coupling) from the head",
    cas="Only inside lock acquisition (TAS lock)",
    locks="Per-node lock, acquired for every node visited, by search, insert and remove",
    validation="No (locks are held throughout, so nothing to validate)",
    reclamation="None deferred: immediate free(); inserts use aligned_alloc, bypassing ssmem",
    deletion="Physical unlink while holding both locks",
    retry="No",
    evidence=[
        ("search(): LOCK(head) then lock each next node before releasing the previous", "51-77"),
        ("insert(): same hand-over-hand walk; node from initialize_ll_marked (aligned_alloc, src/aux/ll_marked.h:65-70)", "79-112"),
        ("remove(): unlink, then ll_marked_delete -> free() (src/aux/ll_marked.h:97-103)", "114-147"),
    ],
    features=dict(lock_free=0, global_sync=0, search_locks=1, optimistic_traversal=0, version_validation=0,
                  restart_on_conflict=0, logical_delete=0, helping=0, deferred_reclamation=0),
)

P["LL_HARRIS_OPT"] = dict(
    file="src/algorithms/linkedlist_harris_opt.h",
    mechanism="Lock-free (Harris), with logical deletion by marking the next pointer",
    cas="Insert: 1 CAS. Remove: 1 CAS to mark + 1 CAS to unlink. Failed CAS retries",
    locks="None",
    validation="Implicit in CAS (expected value must still match)",
    reclamation="ssmem (deferred, timestamp-based)",
    deletion="Logical (mark bit in next pointer) then physical unlink by CAS",
    retry="Yes: do/while around list_search + CAS",
    evidence=[
        ("physical_delete_right(): CAS_PTR unlink, then ssmem_free", "58-73"),
        ("list_search(): unlinks marked nodes it passes (helping)", "75-96"),
        ("harris_find() (used by search): skips marked nodes, no CAS", "98-112"),
        ("harris_insert(): CAS_PTR(&left->next, right, new) in retry loop", "114-137"),
        ("harris_remove(): CAS to set mark bit in retry loop, then physical_delete_right", "139-165"),
    ],
    features=dict(lock_free=1, global_sync=0, search_locks=0, optimistic_traversal=1, version_validation=0,
                  restart_on_conflict=1, logical_delete=1, helping=1, deferred_reclamation=1),
)

P["LL_OPTIK_GL"] = dict(
    file="src/algorithms/linkedlist_optik_gl.h",
    mechanism="Optimistic, one OPTIK version lock for the whole list",
    cas="One 64-bit CAS per update (optik_trylock_version on the global lock)",
    locks="One global version lock; searches take no lock",
    validation="Yes: global version read before traversal must be unchanged at trylock",
    reclamation="ssmem (deferred, timestamp-based)",
    deletion="Physical unlink under the global lock; no mark",
    retry="Yes: goto restart if any update anywhere changed the version",
    evidence=[
        ("search(): traversal without lock", "41-54"),
        ("insert(): read version, traverse, optik_trylock_version(&lock, version) or restart", "56-88"),
        ("remove(): same pattern; unlink; ll_simple_release -> ssmem_free", "90-120"),
        ("member `optik_t lock` (single lock for the list)", "138"),
    ],
    features=dict(lock_free=0, global_sync=1, search_locks=0, optimistic_traversal=1, version_validation=1,
                  restart_on_conflict=1, logical_delete=0, helping=0, deferred_reclamation=1),
)

P["LL_OPTIK"] = dict(
    file="src/algorithms/linkedlist_optik.h",
    mechanism="Optimistic, fine-grained OPTIK version lock per node",
    cas="Insert: 1 CAS (pred). Remove: 2 CAS (pred, curr); failed second CAS reverts the first",
    locks="Per-node version lock; searches take no lock",
    validation="Yes: per-node version recorded during traversal must be unchanged at trylock",
    reclamation="ssmem (deferred, timestamp-based)",
    deletion="Physical unlink; removed node's lock is left held, so later trylocks on it fail (no separate mark)",
    retry="Yes: goto restart on failed trylock",
    evidence=[
        ("search(): traversal without lock", "38-51"),
        ("insert(): record pred version while traversing, optik_trylock_version(&pred->lock) or restart", "53-84"),
        ("remove(): trylock pred and curr, optik_revert on failure, unlink, unlock pred only", "86-123"),
        ("remove(): ll_optik_release(curr) -> ssmem_free (src/aux/ll_optik.h:76-82)", "120"),
    ],
    features=dict(lock_free=0, global_sync=0, search_locks=0, optimistic_traversal=1, version_validation=1,
                  restart_on_conflict=1, logical_delete=0, helping=0, deferred_reclamation=1),
)

P["LL_PUGH"] = dict(
    file="src/algorithms/linkedlist_pugh.h",
    mechanism="Lock-based (Pugh): unlocked search, then lock and move forward under locks",
    cas="Only inside lock acquisition (TAS lock)",
    locks="Per-node lock: pred for insert; pred and removed node for remove",
    validation="No version check; after locking, moves forward hand-over-hand until correct position",
    reclamation="ssmem (deferred, timestamp-based)",
    deletion="Physical unlink; removed node's next is pointed back to pred so concurrent readers recover",
    retry="No restart from head (moves forward under lock instead)",
    evidence=[
        ("search(): search_weak_right, no locks", "47-56"),
        ("search_strong(): unlocked search_weak_left, then lock pred and step forward", "147-162"),
        ("insert(): search_strong, link new node, unlock", "58-82"),
        ("remove(): lock right, unlink, right->next = left (back pointer), ll_locked_release -> ssmem_free", "84-109"),
    ],
    features=dict(lock_free=0, global_sync=0, search_locks=0, optimistic_traversal=1, version_validation=0,
                  restart_on_conflict=0, logical_delete=0, helping=0, deferred_reclamation=1),
)

ALGORITHMS = list(P)


def features_of(algorithm: str) -> dict:
    """Binary feature vector; unknown algorithms get all zeros (and are refused by the predictor)."""
    return dict(P[algorithm]["features"]) if algorithm in P else {k: 0 for k in FEATURES}


def table_rows() -> list[dict]:
    rows = []
    for a, p in P.items():
        rows.append({"Algorithm": a, "Synchronization mechanism": p["mechanism"], "CAS usage": p["cas"],
                     "Lock usage": p["locks"], "Validation": p["validation"], "Retry": p["retry"],
                     "Memory reclamation": p["reclamation"], "Deletion strategy": p["deletion"],
                     "Source": p["file"]})
    return rows


def markdown() -> str:
    L = [f"# Algorithmic properties of the six linked lists", "",
         f"Verified in the source of {REPO}. Line numbers refer to that commit.", "",
         "Build assumptions (verified): `GC := 1` (Makefile:23) routes allocation through ssmem; per-node locks are TAS "
         "spinlocks by default on Linux (comp_flags.mk:57-58), whose acquire is a CAS loop (include/lock_if.h:131); "
         "OPTIK trylock is a 64-bit CAS with a version check (include/optik.h:219-238); ssmem delays reuse with "
         "per-thread timestamps (external/include/ssmem.h:58-70). No list uses hazard pointers or RCU.", "",
         "| Algorithm | Synchronization mechanism | CAS usage | Lock usage | Validation | Retry | Memory reclamation | Deletion strategy |",
         "|---|---|---|---|---|---|---|---|"]
    for r in table_rows():
        L.append("| " + " | ".join(r[c] for c in ["Algorithm", "Synchronization mechanism", "CAS usage", "Lock usage", "Validation",
                                                  "Retry", "Memory reclamation", "Deletion strategy"]) + " |")
    L += ["", "## Evidence", ""]
    for a, p in P.items():
        L.append(f"**{a}** (`{p['file']}`)")
        L += [f"- lines {ln}: {what}" for what, ln in p["evidence"]]
        L.append("")
    L += ["## Binary features used by the model", "",
          "| Feature | Definition | " + " | ".join(ALGORITHMS) + " |", "|---|---|" + "---|" * len(ALGORITHMS)]
    for f, d in FEATURES.items():
        L.append(f"| `{f}` | {d} | " + " | ".join(str(P[a]["features"][f]) for a in ALGORITHMS) + " |")
    return "\n".join(L) + "\n"
