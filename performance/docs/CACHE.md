# Cache Configuration

The storage layout and reranking backend follow [REMORA.pdf, Section 5](../../REMORA.pdf#page=8). Each search process uses the 256 GiB memory budget in Section 6.1.

## Index Placement and Memory Budget

Primary codes, residual codes, and shared model parameters reside in DRAM. Primary and residual codes share vector IDs. Keep graph adjacency in DRAM when it fits within the memory budget. Otherwise, store adjacency on SSD and cache it in DRAM.

Graph storage, codes, codebooks and transforms, FP32-vector caches, adjacency caches, lookup structures, and runtime allocations all count toward the process budget. Check the actual cache allocations in `ready.json` and measured peak RSS in the report.

## Reranking and SSD Access

Vanilla and REMORA use the same exact-reranking backend and cache policy. Exact reranking selects the final beam's top-`R` candidates and scores their original FP32 vectors with AVX-512 inner-product kernels.

For SSD-backed vectors, candidate IDs are translated into file offsets. Read requests are ordered by storage address. Candidates sharing a storage block reuse the same read within a query. Aligned buffers and `O_DIRECT` reads bypass the operating-system page cache.

FP32-vector I/O and exact scoring are included in query timing. Offline cache preparation is excluded. Held-out test queries are excluded from cache-content selection.

## Cache Inputs

When all FP32 reranking vectors fit within the budget, configure:

```json
"cache": {"mode": "all-fp32", "graph_storage": "resident"}
```

For a profiled FP32 cache and SSD adjacency, configure:

```json
"cache": {
  "mode": "profiled-fp32",
  "graph_storage": "disk",
  "source": "../work/cache",
  "max_rows": 1000000,
  "adjacency_mib": 4096,
  "adjacency_source": "../work/cache/adjacency"
}
```

Paths are relative to the experiment config. Set cache capacities to fit the remaining memory after index and runtime allocations. Use a positive adjacency-cache budget with its prepared adjacency files.

Prepare cache files from auxiliary queries:

```bash
build/remora_graph_offsets input/graph.index work/graph-offsets.bin

build/remora_cache_prepare \
  --primary-kind opq-pq \
  --model input/primary_model.bin --codes input/primary_codes.bin \
  --graph input/graph.index --offsets work/graph-offsets.bin \
  --base input/base.fbin --train-queries input/query.build.fbin \
  --profile-queries 1000 --profile-beam 200 --profile-rerank 200 \
  --cache-rows 1000000 --threads 8 --memory-limit-gib 256 \
  --adjacency-cache-mib 4096 --output work/cache
```

The cache source contains ranked vector IDs and FP32 payloads. An adjacency profile contains graph records and their lookup structures. Input signatures bind these artifacts to the graph, primary representation, base vectors, and auxiliary query file. The backend preserves the graph entry point and neighbor order.
