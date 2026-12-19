# Functional But In-Place Rust

Use the first section in a repository’s `AGENTS.md`. The rest is a worked review exercise and a reading guide.

## Instructions for a coding agent

- Describe the transformation as a function of its inputs. Keep I/O, clock reads and hidden randomness outside the core. Pass required state explicitly. Specify which previous versions must remain observable, including on error.
- Model alternatives with enums and exhaustive matches. Use `Option` for absence and `Result` for failure. For a sequence of events, consider `fold` or `try_fold` over the owned state. Keep the order of effects and floating-point operations explicit.
- Check the caller’s last use of the input. For read-only access, borrow. When the old value can be consumed, prefer a transition such as `fn step(mut self, event: Event) -> Self`. Reuse its owned storage through a private `&mut` helper when useful. Respect existing public APIs.
- Check ownership at the level of each buffer or node. Moving an `Arc` transfers a handle. Other owners can still exist. For snapshots, use copy-on-write at the smallest practical unit. Keep unaffected subtrees shared.
- Inspect the caller for a new `.clone()` introduced to satisfy the consuming API. Account for copies, fresh allocations, deallocations and stack depth separately. Verify any allocation bound in the implementation. Rust can optimize some `Vec` iterator pipelines in place, but `collect` leaves the allocation strategy unspecified.
- Test the result against an independent, straightforward implementation. For persistent state, retain an old version through the update and check both versions. Separately measure the unique and shared paths. Report the inputs, build mode, measured allocation counts and bytes, and any unverified bounds.

## Review exercise — update scattered scores

Given a vector of `n` scores and `k` ordered index/value edits, return the revised scores. Borrow the edits as a slice. All indices are valid. If an index repeats, the last edit wins. Assume finite `f32` values. Start with an empty edit list, one edit, and two writes to the same index.

| Caller requirement | What the agent should recognize |
| --- | --- |
| Only the new vector is needed | Move the `Vec<f32>` into the operation, assign into existing slots in edit order, and return it. The update takes O(k) work and requires zero fresh heap allocations. Check that the caller did not clone the vector first. |
| A snapshot of the same `Arc<Vec<f32>>` remains live | The first `Arc::make_mut` with another strong owner clones all n elements. Even one edit can cost O(n). Return early for an empty edit list. |
| Many snapshots and sparse edits | Consider a persistent tree of chunks. Trace the paths and chunks copied on first writes. Include the cost of copying any outer directory. A flat vector of shared chunks can still require copying every handle. |

**Correctness check.** For each position in the original vector, scan the edits backward for the first matching index and otherwise keep the original value. This slow test oracle uses a different algorithm from forward assignment. Keep the snapshot live and check that it still contains its original values.

**Resource check.** Prepare inputs outside the measured interval. For the unique vector, assert zero allocations during the update. For shared storage, separately measure the first edit with a live snapshot and a second edit after detaching. Keep the result observable. A matching buffer address alone cannot exclude temporary allocations. Use [dhat’s heap tests](https://docs.rs/dhat/latest/dhat/#heap-usage-testing) in isolated integration tests or the repository’s own allocator instrumentation.

## Sources to open while coding

1. **Learn the idea.** [The Koka book, §3.5](https://koka-lang.github.io/koka/doc/book.html#sec-fbip) explains tree rotations and traversal. [Perceus, §§2.5–2.6](https://xnning.github.io/papers/perceus.pdf#page=4) shows how unique nodes are reused and shared paths are copied.
2. **Study an owned numerical transformation.** Compare [ndarray’s mapv_into implementation](https://docs.rs/ndarray/0.17.2/src/ndarray/impl_methods.rs.html#3004-3016) with [ArcArray’s sharing rules](https://docs.rs/ndarray/latest/ndarray/type.ArcArray.html). Check element cloning and callback effects separately from buffer reuse.
3. **Study persistent updates.** Trace [rpds insert and insert_mut](https://docs.rs/rpds/latest/src/rpds/map/red_black_tree_map/mod.rs.html#840-856) into [the node update](https://docs.rs/rpds/latest/src/rpds/map/red_black_tree_map/mod.rs.html#372-390). Read [imbl on in-place mutation](https://docs.rs/imbl/latest/imbl/#in-place-mutation) and [Neon’s indexing case study](https://neon.com/blog/persistent-structures-in-neons-wal-indexing).
4. **Check the exact Rust guarantees.** Read [Arc::make_mut](https://doc.rust-lang.org/std/sync/struct.Arc.html#method.make_mut), including weak references, and [Vec’s FromIterator allocation behavior](https://doc.rust-lang.org/std/iter/trait.FromIterator.html#allocation-behavior). Use [The Rust Performance Book](https://nnethercote.github.io/perf-book/heap-allocations.html) for profiling.
5. **Separate the proof obligations.** [Aeneas](https://arxiv.org/abs/2206.07185) explains the functional meaning of borrows in a subset of Rust. [FP², §§1.3–1.4 and 2.4–2.5](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/07/fip.pdf#page=5) distinguishes heap and stack guarantees in Koka. These guarantees require separate justification in Rust.
