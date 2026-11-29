# Algorithmic properties of the six linked lists

Verified in the source of LPD-EPFL/ASCYLIB-Cpp @ 3735119. Line numbers refer to that commit.

Build assumptions (verified): `GC := 1` (Makefile:23) routes allocation through ssmem; per-node locks are TAS spinlocks by default on Linux (comp_flags.mk:57-58), whose acquire is a CAS loop (include/lock_if.h:131); OPTIK trylock is a 64-bit CAS with a version check (include/optik.h:219-238); ssmem delays reuse with per-thread timestamps (external/include/ssmem.h:58-70). No list uses hazard pointers or RCU.

| Algorithm | Synchronization mechanism | CAS usage | Lock usage | Validation | Retry | Memory reclamation | Deletion strategy |
|---|---|---|---|---|---|---|---|
| LL_LAZY | Lock-based, optimistic traversal with validation (lazy list) | Only inside lock acquisition (TAS lock) | Per-node lock: insert locks pred; remove locks pred and curr | Yes: parse_validate checks both nodes unmarked and still adjacent | Yes: do/while loop re-traverses from head when validation fails | ssmem (deferred, timestamp-based) | Logical (marked = 1) then physical unlink, under both locks |
| LL_COUPLING | Lock-based, hand-over-hand (lock coupling) from the head | Only inside lock acquisition (TAS lock) | Per-node lock, acquired for every node visited, by search, insert and remove | No (locks are held throughout, so nothing to validate) | No | None deferred: immediate free(); inserts use aligned_alloc, bypassing ssmem | Physical unlink while holding both locks |
| LL_HARRIS_OPT | Lock-free (Harris), with logical deletion by marking the next pointer | Insert: 1 CAS. Remove: 1 CAS to mark + 1 CAS to unlink. Failed CAS retries | None | Implicit in CAS (expected value must still match) | Yes: do/while around list_search + CAS | ssmem (deferred, timestamp-based) | Logical (mark bit in next pointer) then physical unlink by CAS |
| LL_OPTIK_GL | Optimistic, one OPTIK version lock for the whole list | One 64-bit CAS per update (optik_trylock_version on the global lock) | One global version lock; searches take no lock | Yes: global version read before traversal must be unchanged at trylock | Yes: goto restart if any update anywhere changed the version | ssmem (deferred, timestamp-based) | Physical unlink under the global lock; no mark |
| LL_OPTIK | Optimistic, fine-grained OPTIK version lock per node | Insert: 1 CAS (pred). Remove: 2 CAS (pred, curr); failed second CAS reverts the first | Per-node version lock; searches take no lock | Yes: per-node version recorded during traversal must be unchanged at trylock | Yes: goto restart on failed trylock | ssmem (deferred, timestamp-based) | Physical unlink; removed node's lock is left held, so later trylocks on it fail (no separate mark) |
| LL_PUGH | Lock-based (Pugh): unlocked search, then lock and move forward under locks | Only inside lock acquisition (TAS lock) | Per-node lock: pred for insert; pred and removed node for remove | No version check; after locking, moves forward hand-over-hand until correct position | No restart from head (moves forward under lock instead) | ssmem (deferred, timestamp-based) | Physical unlink; removed node's next is pointed back to pred so concurrent readers recover |

## Evidence

**LL_LAZY** (`src/algorithms/linkedlist_lazy.h`)
- lines 61-75: search(): wait-free traversal, no lock, checks mark
- lines 25-29: parse_validate(): !pred->marked && !curr->marked && pred->next == curr
- lines 76-116: insert(): unlocked traversal, LOCK(pred), validate, retry loop
- lines 118-160: remove(): LOCK(pred), LOCK(curr), validate, curr->marked = 1, unlink
- lines 149: remove(): ll_marked_release(curr) -> ssmem_free (src/aux/ll_marked.h:89-94)

**LL_COUPLING** (`src/algorithms/linkedlist_coupling.h`)
- lines 51-77: search(): LOCK(head) then lock each next node before releasing the previous
- lines 79-112: insert(): same hand-over-hand walk; node from initialize_ll_marked (aligned_alloc, src/aux/ll_marked.h:65-70)
- lines 114-147: remove(): unlink, then ll_marked_delete -> free() (src/aux/ll_marked.h:97-103)

**LL_HARRIS_OPT** (`src/algorithms/linkedlist_harris_opt.h`)
- lines 58-73: physical_delete_right(): CAS_PTR unlink, then ssmem_free
- lines 75-96: list_search(): unlinks marked nodes it passes (helping)
- lines 98-112: harris_find() (used by search): skips marked nodes, no CAS
- lines 114-137: harris_insert(): CAS_PTR(&left->next, right, new) in retry loop
- lines 139-165: harris_remove(): CAS to set mark bit in retry loop, then physical_delete_right

**LL_OPTIK_GL** (`src/algorithms/linkedlist_optik_gl.h`)
- lines 41-54: search(): traversal without lock
- lines 56-88: insert(): read version, traverse, optik_trylock_version(&lock, version) or restart
- lines 90-120: remove(): same pattern; unlink; ll_simple_release -> ssmem_free
- lines 138: member `optik_t lock` (single lock for the list)

**LL_OPTIK** (`src/algorithms/linkedlist_optik.h`)
- lines 38-51: search(): traversal without lock
- lines 53-84: insert(): record pred version while traversing, optik_trylock_version(&pred->lock) or restart
- lines 86-123: remove(): trylock pred and curr, optik_revert on failure, unlink, unlock pred only
- lines 120: remove(): ll_optik_release(curr) -> ssmem_free (src/aux/ll_optik.h:76-82)

**LL_PUGH** (`src/algorithms/linkedlist_pugh.h`)
- lines 47-56: search(): search_weak_right, no locks
- lines 147-162: search_strong(): unlocked search_weak_left, then lock pred and step forward
- lines 58-82: insert(): search_strong, link new node, unlock
- lines 84-109: remove(): lock right, unlink, right->next = left (back pointer), ll_locked_release -> ssmem_free

## Binary features used by the model

| Feature | Definition | LL_LAZY | LL_COUPLING | LL_HARRIS_OPT | LL_OPTIK_GL | LL_OPTIK | LL_PUGH |
|---|---|---|---|---|---|---|---|
| `lock_free` | No locks on any path; updates use CAS on next pointers. | 0 | 0 | 1 | 0 | 0 | 0 |
| `global_sync` | A single synchronization word serialises every update in the list. | 0 | 0 | 0 | 1 | 0 | 0 |
| `search_locks` | The read-only search acquires locks. | 0 | 1 | 0 | 0 | 0 | 0 |
| `optimistic_traversal` | Updates locate their position without holding any lock, then synchronise. | 1 | 0 | 1 | 1 | 1 | 1 |
| `version_validation` | Validation compares a version number recorded during traversal. | 0 | 0 | 0 | 1 | 1 | 0 |
| `restart_on_conflict` | A failed validation or CAS restarts the operation from the head. | 1 | 0 | 1 | 1 | 1 | 0 |
| `logical_delete` | Removal first marks the node (flag or pointer bit) before unlinking it. | 1 | 0 | 1 | 0 | 0 | 0 |
| `helping` | Operations finish other threads' pending removals. | 0 | 0 | 1 | 0 | 0 | 0 |
| `deferred_reclamation` | Removed nodes go to the ssmem allocator, which delays reuse until it is safe. | 1 | 0 | 1 | 1 | 1 | 1 |
