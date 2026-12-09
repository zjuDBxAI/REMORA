# Timing and Metrics

## Full Query: `online`

Each worker starts its query timer before preparing the primary context. The timer includes primary query transforms and lookup tables, residual projection and lookup tables, query-dependent pruning bounds, graph traversal, reranking I/O and FP32 scoring, final Top-10 selection, and query-context destruction.

The concurrent batch timer encloses native worker creation, query dispatch, query execution, and worker joins. QPS is `query_count / batch_seconds`. Per-query durations exclude waiting for dispatch to an available worker. P50, P95, and P99 use the nearest-rank percentile: sorted index `ceil(p * N) - 1`.

Both timers exclude index/model loading, prepared-context setup for the optional mode below, cache profiling/materialization, prefaulting, untimed warm-up, result-file writing, and Python reporting. QPS and latency describe different aspects of the concurrent workload; QPS is not obtained by taking the reciprocal of the mean query latency.

## Prepared Queries: `prepared`

Primary contexts, residual lookup tables, and applicable query bounds are prepared for the query set before measurements. The per-query timer starts in the graph-search function and includes traversal, reranking, and final selection.

Prepared-context memory is still included in process memory. This mode is useful for analyzing search after table preparation. Its observations carry `timing_mode=prepared` and remain separate from full-query measurements.

## Separate Phase Diagnostics

Formal rounds run with `phase_timing=0`. Separate diagnostic rounds enable phase timers for preparation, graph traversal, reranking, finalization, and cleanup/other time. Preparation is split into primary, residual, and bounds work.

The native check verifies that the phase sum matches total query latency within `1e-8` ms. The diagnostic CSV contains each query's phases and their aggregates. Phase instrumentation can affect runtime, so these rounds are excluded from headline aggregates and speedups.

## Warm-up and Repeats

Each measured point starts with the configured number of untimed auxiliary queries, default 100. Measured queries come from the test matrix and use the matching ground truth. Cache-profile queries come from a separate file. The benchmark never trains a cache from test-query access counts.

Screening observations use fewer queries and are used only for configuration selection. Formal observations use the configured full query count. Three formal repeats are the default. A configuration enters the aggregate only after all its repeats complete, with identical recall and matching timing/workload metadata.

## Search Work Counters

- `visited`: unique node IDs entered into the traversal visited set, including the entry point. This can include candidates rejected by the beam or residual bounds.
- `expanded`: nodes whose adjacency is expanded.
- `comparisons`: primary score comparisons counted by the native search.
- `remora_*`: residual-code reads, lookup reads, completed corrections, and skipped corrections counted by the optimized residual path.
- `cache_hit_rate`: FP32 reranking-vector hits divided by vector accesses. With no reranking accesses, the native value is zero.
- `graph_hit_rate`: expanded adjacency records served by resident graph pages or the explicit adjacency cache.
- `direct_ops_per_query`: explicit aligned `O_DIRECT` read calls for graph records and reranking vectors, averaged over queries.
- `process_read_bytes`: Linux process read-byte delta for the measured batch. It has a different scope from explicit read counters.

## Resource Boundaries

The native process sets `RLIMIT_AS` before mapping the primary representation. It also rejects observations whose peak RSS or peak virtual size exceeds the configured limit. `RLIMIT_AS` limits virtual address space; it is not a cgroup RAM quota. The planning reserve leaves room for runtime allocations but is not a separate RSS category.

Worker affinity selects distinct physical cores. It does not isolate memory bandwidth, shared CPU caches, SSD queues, or system-wide activity. The runner does not stop unrelated jobs. The optional `mlockall` setting requires an adequate existing memlock allowance.
