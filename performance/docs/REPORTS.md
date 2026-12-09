# Report Definitions

All reports are written below the run's `report/` directory. Raw observations remain under `runs/<dataset>/<quantizer>/<variant>/<stage>/raw/` with completion markers.

| File | Contents |
|---|---|
| `measurements.csv` | Screening, formal, diagnostic, and memory rows, each with an explicit stage and source path |
| `formal-aggregate.csv` | Complete formal configurations; repeat medians plus QPS minima/maxima |
| `curve-points.csv` | Observed points selected for each metric and plotting policy |
| `percent-coverage.csv` | Observed point counts in one-percentage-point recall bins, including unfilled bins |
| `equal-recall.csv` | Fastest observed QPS at each recall target, or an explicit unachieved target |
| `speedup.csv` | Equal-target QPS ratios with actual recalls and selected L/R values |
| `speedup-summary.csv` | Arithmetic/geometric means and min/max ratios over explicitly listed, mutually reached targets |
| `phase-diagnostics.csv` | Separate instrumented rounds; excluded from headline performance |
| `memory-index.csv` | Fresh-process memory controls, byte counts, GiB, and compression scopes |
| `matched-visits.csv` | Maximum observed visit reduction under the configured recall and QPS constraints |
| `matched-visits-feasible.csv` | All observed visit pairs that satisfy those constraints |

## Median and Extrema Policies

The median policy takes the median QPS and latency statistics across the configured repeats for each L/R pair. The extrema policy takes minimum baseline QPS and maximum REMORA QPS across repeats. Variant `role` determines the side: an ordinary residual model should use `baseline`, and REMORA uses `remora`.

P50/P95/P99 remain repeat medians under both plotting policies. Extrema plots do not imply that their QPS and latency values came from one jointly selected repeat. Policy names are stored in the curve and equal-recall CSVs.

For a recall target, select the fastest measured configuration whose actual recall reaches that target. There is no interpolation. A higher achieved recall can exceed the stated target. Speedup is REMORA QPS divided by baseline QPS under the same timing policy and target.

## Memory and Index Storage

The fixed-point memory control runs in a separate fresh native process. Its peak RSS is process-wide and includes models, indexes, caches, query state, worker workspaces, and allocator/runtime overhead. It is not an index-only memory measurement.

Native memory categories are graph memory, primary code storage, residual code storage, shared codebooks/transforms, and the RSS remainder labeled runtime including caches. Cache payload and lookup bytes are also exported separately; they are already within the memory categories and must not be added again.

These categories combine resident file sizes and measured RSS. They are an accounting estimate, not a physical-page ownership trace. `runtime_other_estimate_bytes` subtracts the explicit vector cache from the RSS remainder. `memory_stack_valid` identifies rows with a nonnegative remainder. Memory figures skip invalid stacks rather than inventing balancing values.

Actual index storage counts unique graph, primary model/code, and residual model/code files. Files sharing an inode are counted once. FP32 reranking files, derived offset sidecars, cache copies, and offline training outputs are excluded from index storage and described separately.

`code_compression` divides original FP32 bytes per vector by stored primary-plus-residual record bytes. It excludes graph and shared parameters. `index_compression` divides FP32 database bytes plus this same graph's bytes by actual index bytes. The reference scope is explicit because graph files can differ between primary families.

All GiB columns use `bytes / 1073741824`. Exact byte fields remain available. The root configuration's GiB memory limit uses the same unit.

## Matched Visit Reduction

Both variants must fall inside the configured recall band. The QPS gap is

```text
abs(QPS_baseline - QPS_remora) / ((QPS_baseline + QPS_remora) / 2).
```

Among eligible measured pairs, the selected pair maximizes

```text
100 * (1 - visited_remora / visited_baseline).
```

This selection is an observed maximum under the constraints, not the reduction at each method's individually fastest configuration. No artificial slowdown is applied. An unmatched case is labeled `NEEDS_SUPPLEMENT`; the matching command analyzes existing measurements and does not silently launch more tests.
