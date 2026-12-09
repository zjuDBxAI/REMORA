# Timing and Metrics

The evaluation follows [REMORA.pdf, Section 6.1](../../REMORA.pdf#page=9).

## Experimental Setup

Experiments run on Ubuntu 24.04.1 LTS with two Intel Xeon Platinum 8558 processors and NVMe SSD storage. Online retrieval uses eight query workers on a fixed set of eight physical cores. Each worker processes one query at a time, with no intra-query parallelism. Each search process has a 256 GiB memory budget.

Methods are timed sequentially, without concurrent training, encoding, graph construction, or other retrieval benchmarks from the pipeline. Each configuration processes the same 10,000 held-out test queries. Test queries are excluded from model training, graph construction, and cache-content selection. Repeat each retrieval benchmark three times under the same configuration and report the mean across the three runs.

## Query Timing

Use `timing_mode: "online"`. Query timing includes:

- Primary query transforms and lookup-table preparation.
- Residual query projection and lookup-table preparation.
- Query-dependent scoring bounds, scoring, and graph traversal.
- Candidate selection and final Top-10 selection.
- FP32 vector I/O and exact scoring when reranking is enabled.

Each query prepares its primary scoring context and residual lookup tables once, then reuses them throughout traversal. Each worker maintains its own search state and reuses its candidate, visited-node, and scoring buffers. Query-context cleanup is included in query timing.

Index loading, offline cache preparation, untimed warm-up, result-file writing, and report generation are outside query timing. Cache hits and SSD reads during a query are part of the measured execution.

## Retrieval Metrics

**Recall@10** is the fraction of exact Top-10 neighbors retrieved, averaged over queries. Ground-truth neighbors and exact reranking use FP32 inner-product scores.

**QPS** is the number of measured queries divided by the concurrent batch wall time. The batch includes query execution on the eight workers.

**P95 latency** is the 95th percentile of individual query durations within a run. Compute P95 for each run, then report its mean across the three runs. QPS is also averaged across the three runs of the same configuration.

## Search and Memory Metrics

The mean number of visited nodes per query measures traversal work. A visited node is a unique vector ID entered into the traversal visited set, including the entry point. Expanded nodes are those whose adjacency lists are explored.

Compressed-index size measures persistent index storage. Peak resident set size (RSS) measures process memory. The memory breakdown contains graph index, primary codes, residual codes, codebooks and transforms, and runtime allocations including caches. See [Cache Configuration](CACHE.md) and [Report Definitions](REPORTS.md).
