# Cache Configuration

The cache backend and ranking rules are extracted from the existing benchmark. Sample-query profiling follows the access-frequency approach used in the project's DiskANN-style cache adaptation. The index remains a RoarGraph index.

## Fully Cached Reranking Vectors

```json
"cache": {"mode": "all-fp32", "graph_storage": "resident"}
```

The native process maps and prefaults all FP32 vectors and creates an ID-to-cache-slot table. Initialization fails when the configured budget cannot hold this working set and reserve. Reranking reads are then served by memory.

## Prepare a Neutral Sample-Query Cache

Generate offsets if they do not already exist:

```bash
build/remora_graph_offsets input/graph.index work/graph-offsets.bin
```

Profile primary-only traversal and materialize a cache:

```bash
build/remora_cache_prepare \
  --primary-kind opq-pq \
  --model input/primary_model.bin --codes input/primary_codes.bin \
  --graph input/graph.index --offsets work/graph-offsets.bin \
  --base input/base.fbin --train-queries input/query.build.fbin \
  --profile-queries 1000 --profile-beam 200 --profile-rerank 200 \
  --cache-rows 1000000 --threads 8 --memory-limit-gib 256 \
  --adjacency-cache-mib 0 --output work/neutral-cache
```

For small collections, set `--cache-rows` to no more than the node count. The profiler counts candidate accesses, orders them by decreasing frequency and increasing ID for ties, and caches the selected FP32 vectors. The cache may contain fewer than the requested rows when the profile exposes fewer unique candidates. Candidate profiling itself does not fetch FP32 vectors; materialization reads the selected rows afterward.

To also prepare an adjacency cache, set a positive `--adjacency-cache-mib`. It ranks adjacency records by expansion frequency and stores the original records without changing neighbor order. Outputs are written under `work/neutral-cache/adjacency`.

Cache preparation is offline and excluded from query timers. It needs its own memory and disk space; the supplied row count is an explicit materialization limit.

## Load a Profiled Cache

```json
"cache": {
  "mode": "profiled-fp32",
  "graph_storage": "disk",
  "source": "../work/neutral-cache",
  "max_rows": 1000000,
  "adjacency_mib": 4096,
  "adjacency_source": "../work/neutral-cache/adjacency"
}
```

Use a positive adjacency budget only when its profile exists. Relative paths above are resolved from the experiment config. The native process loads the ranked vector-cache prefix that fits its remaining budget and `max_rows`. The file must contain at least the available selected rows.

The runner checks profile signatures against the graph, primary model/codes, base vectors, and auxiliary query file. It checks that ranked IDs and vector payload share the same signature. An adjacency profile must share the vector profile's provenance. Cache files also enter the run binding used for resume.

To compare ordinary residual64 with REMORA64 at equal cache capacity, supply the same neutral source and the same feasible `max_rows` to both variants. Confirm the actual `cache_rows` and payload in their `ready.json` files. The common memory limit alone does not imply equal cache capacity.

## Vector Cache Disabled

With a valid profiled source, set `max_rows` to zero to disable vector-cache hits. FP32 reranking vectors are read through the same direct-I/O backend. The existing ID lookup allocation remains part of memory accounting. Set `adjacency_mib` to zero to disable the explicit adjacency cache; graph placement remains an independent setting.

## Historical Per-Variant Profiles

A variant may contain a `cache` object that overrides its case-level cache settings. Imported server configurations use this to preserve older per-variant profiles. Neutral shared-cache comparisons should point both arms at the same source and row cap.
