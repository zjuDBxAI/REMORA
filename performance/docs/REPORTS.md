# Report Definitions

Reports follow [REMORA.pdf, Sections 6.1–6.3](../../REMORA.pdf#page=9). Repeat each retrieval benchmark three times under the same configuration and report the mean across the three runs.

## Result Files

Reports are written below the run's `report/` directory. Raw observations remain under `runs/<dataset>/<quantizer>/<variant>/<stage>/raw/` with completion markers.

| File | Contents |
|---|---|
| `measurements.csv` | Per-run measurements with stage and source paths |
| `formal-aggregate.csv` | Complete formal configurations, with metrics averaged across three runs |
| `curve-points.csv` | Measured Recall–QPS and latency points |
| `percent-coverage.csv` | Observed point counts in one-percentage-point recall bins |
| `equal-recall.csv` | Fastest measured configuration meeting each recall target |
| `speedup.csv` | Equal-recall QPS ratios, actual recalls, and selected `L`/`R` values |
| `speedup-summary.csv` | Speedup summaries over the listed, mutually reached targets |
| `phase-diagnostics.csv` | Separate phase measurements for query preparation, traversal, and reranking |
| `memory-index.csv` | Index bytes, peak RSS, memory components, and compression ratios |
| `matched-visits.csv` | Visit-count comparison at matched recall and throughput |
| `matched-visits-feasible.csv` | Measured pairs satisfying the visit-matching constraints |

## Three-Run Means and Figures

For each configuration, average QPS and latency statistics across its three runs. Compute P95 latency within each run, then average the three P95 values. Keep query preparation, scoring, graph traversal, candidate selection, and enabled FP32 I/O and exact reranking inside the query timer.

```bash
remora-bench report --root work/performance
remora-bench plot --root work/performance --policy mean
```

Use `plot_policy=mean` in the exported curve points and `policy=mean` in equal-recall and speedup tables.

The curves use measured configurations. At each Recall@10 target, select the fastest measured configuration whose actual recall meets the target, without interpolation. Report the achieved recall and selected beam capacity `L` and reranking depth `R`.

Equal-recall speedup is REMORA QPS divided by Vanilla QPS at the same recall target. Both methods use the same primary representation, graph topology, query splits, entry point, stopping rule, search grid, reranking backend, and cache policy.

## Matched-Throughput Search Work

Compare the mean number of visited nodes per query at matched recall and throughput. The main-text comparison uses T2I-1M at 90% Recall@10. The extended comparison uses 90% on the other reported workloads and 70% on T2I-1B.

The matching report records each method's actual recall, QPS, visited nodes, and selected `L`/`R`. Visit reduction is:

```text
100 * (1 - visited_REMORA / visited_Vanilla).
```

## Index Storage and Peak Memory

Compressed-index size counts the graph index, primary representation, residual codes, and shared codebooks and transforms. Files sharing an inode are counted once. Original FP32 reranking vectors, cache copies, derived offset sidecars, and offline training outputs are accounted for separately from the persistent compressed index.

Peak RSS is process-wide. It includes resident graph storage, codes, model parameters, caches, query state, and worker workspaces. The memory breakdown contains:

- Graph index.
- Primary codes.
- Residual codes.
- Codebooks and transforms.
- Runtime allocations, including caches.

Cache payload and lookup bytes are exported separately and are already included in process memory. The runtime remainder is estimated from measured RSS after subtracting the listed index components. Rows with an invalid memory stack are identified by `memory_stack_valid`.

Each 64-bit residual code adds eight bytes per vector. Shared residual codebooks and transforms contribute additional index bytes. `code_compression` compares FP32 bytes per vector with primary-plus-residual code bytes. `index_compression` compares the FP32 database plus the same graph with the complete compressed index.

GiB columns use `bytes / 1073741824`. Exact byte counts are retained.
