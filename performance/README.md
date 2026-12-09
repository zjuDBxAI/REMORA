# REMORA Performance Tests

This package measures graph-search performance for primary quantizers and their residual variants. It includes the optimized native benchmark, cache preparation, parameter screening, repeat measurements, memory statistics, result aggregation, visit-count matching, and plots.

Supported primary families are **OPQ-PQ, QAQ, Extended RaBitQ, SAQ, and LeanVec-OOD**. The optimized residual path expects eight 8-bit groups, or **64 bits per vector**. Ordinary 64-bit residual models can use the same runner and native scoring path.

## Measurement Protocol

The default configuration uses:

- Eight query workers pinned to eight distinct physical cores, with one query per worker and no intra-query parallelism.
- A 256 GiB process address-space limit and an 8 GiB planning reserve.
- 100 untimed warm-up queries before each measured point.
- A 2,000-query screening pass followed by 10,000-query formal runs with three repeats.
- **Full-query timing:** primary query preparation, residual projection and lookup tables, query-dependent bounds, graph traversal, exact reranking, final selection, and context cleanup.

QPS is the number of queries divided by the measured concurrent batch wall time. P50/P95/P99 are percentiles of individual query durations. Index loading, cache preparation, warm-up, result serialization, and report generation are outside the timers. See [Timing and Metrics](docs/TIMING.md) for exact boundaries.

The optional `prepared` mode starts after query contexts and tables have been prepared. It is labeled separately and serves search-stage cost analysis. It must not be merged with full-query results.

## Install and Build

Requirements: Linux x86-64 with the AVX-512 instructions used by the native kernels, Python 3.9+, CMake 3.17+, a C++20 compiler, glog, fmt, gflags, and pthreads. The Python runner uses the standard library. Matplotlib is optional for plots.

```bash
python -m pip install -e '.[plot]'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

For dependencies in Conda or another custom prefix, add `-DCMAKE_PREFIX_PATH=/path/to/environment`. The package contains the required primary-quantizer headers and native model readers. It builds independently of the method-code package.

## Configure Inputs

Edit [configs/example.json](configs/example.json). All data paths in a config are resolved relative to the config file. `--native-dir`, when provided, is relative to the current directory.

Each case defines a dataset, primary quantizer, fixed graph, model and codes, FP32 base vectors, test queries, Top-10 ground truth, and separate cache-profile queries. It also lists the variants to compare. Data matrices use the project's `fbin`/`ibin` formats.

Ground truth may contain an ID matrix alone or the standard ID matrix followed by a same-size FP32 distance matrix. The benchmark reads the ID portion.

Native primary names are `opq-pq`, `qaq`, `extended-rabitq`, `saq`, and `leanvec-ood`. For each residual variant, supply `ji_model` and `ji_codes`. These can reference either REMORA64 or an ordinary 64-bit residual model in the same native format. Residual training and graph construction are handled by the separate method package.

`cpus: null` selects distinct physical cores from the current CPU affinity. Set an explicit list to choose the cores. `lock_memory` enables `mlockall` when the environment permits it; the example leaves it disabled. The effective settings and native command are saved with every session.

## Run the Tests

Inspect the resolved workload without executing queries:

```bash
remora-bench plan --config configs/example.json --native-dir build
```

Run screening, formal measurements, diagnostics, and memory controls:

```bash
remora-bench run \
  --config configs/example.json \
  --native-dir build \
  --output work/performance
```

The default `short-dense` grid uses beams 20–200 in steps of 5 and 250–2000 in steps of 50. Reranking depths are 0 and 10–200 in steps of 5. Depths above a beam are clipped, and duplicate pairs are removed. The `original-grid` preset uses beams 100–2000 in steps of 50. Explicit `beams` and `reranks` arrays override a preset.

`percent-frontiers` selects configurations from screening results. It retains measured recall-bin representatives, QPS/latency frontiers, target-recall winners, and the maximum-recall endpoint. All variants of a case formally measure the union of selected pairs. Use `selection: "all"` to formally measure every grid pair.

Formal results are measured again with the full query set. Coverage is reported from their actual recall values. Missing percentage bins remain explicit; no point is interpolated or assigned an invented recall. Add finer beam/rerank values in a new config when supplementation is needed.

Variant order rotates across formal repeats, and parameter order is shuffled deterministically. One native index is active at a time. Cooperating suites under the same output parent share a timing lock. CPU affinity does not reserve the server's memory bandwidth, SSD, or other shared resources; run formal tests without competing workloads when collecting isolated results.

## Caches and Memory

Use `cache.mode: "all-fp32"` when all reranking vectors fit. Use `"profiled-fp32"` with `source` pointing to a prepared sample-query cache for larger collections. Graph storage can be `resident`, `disk`, or `auto`. The benchmark uses the original graph entry and preserves adjacency order.

See [Cache Configuration](docs/CACHE.md) for neutral cache generation, adjacency caching, shared-cache comparisons, and cache-disabled vector reads. Cache profiles use auxiliary queries, separate from held-out test queries. Input identities and cache signatures are checked before reuse.

Each variant has the same configured memory limit. Automatic vector-cache capacity can differ because fixed representations occupy different amounts of memory. For an equal-capacity residual comparison, use the same neutral cache source and the same feasible `max_rows` for both arms. Per-variant cache overrides are also supported for historical configurations.

The memory control uses a fresh process at `memory_point`, default `[200, 200]`. Reports include graph, primary codes, residual codes, codebooks/transforms, runtime including caches, actual index bytes, measured peak RSS, code compression, and index compression. All binary-size columns use **GiB**, with exact byte counts retained. See [Reports](docs/REPORTS.md) for accounting scopes.

## Progress and Resume

```bash
watch -n 10 remora-bench status --root work/performance
```

Progress is saved in `progress.json`. Each session has a `native.log`, `command.json`, and `ready.json`. Each completed parameter point has its own metrics, query latencies, result IDs/scores, and completion marker.

Rerun the same command to reuse completed points. The runner binds the output to the resolved configuration, input file identities, cache artifacts, and native binary hash. Changed inputs require a fresh output directory. An interrupted point is recomputed.

Create `work/performance/pause.flag` to stop at a point boundary. Remove it and rerun to continue. Signal interruption stops the active native session. These controls affect this runner's child processes only.

## Reports and Figures

```bash
remora-bench report --root work/performance
remora-bench plot --root work/performance --policy median
remora-bench plot --root work/performance --policy extrema
remora-bench matched-visits --root work/performance
```

The **median** policy aggregates each configuration across repeats. The **extrema** policy uses the baseline's minimum QPS and REMORA's maximum QPS across repeats. Latencies remain repeat medians at the selected configurations. Both policies are labeled in the output.

Equal-recall speedups use the fastest measured configuration reaching each target, without interpolation. Visit matching uses recall 88.8%–90.2% and a QPS gap of at most 5%; T2I-1B uses 69.8%–70.2%. The selected pair maximizes the observed visit reduction within those bounds. CLI flags can change the bands and tolerance. Unmatched cases are marked `NEEDS_SUPPLEMENT`.

Plots combine quantizers in dataset panels. They include QPS–Recall, P50/P95/P99–Recall, and memory composition. PDF, SVG, PNG, and plotting-point CSV outputs are generated under `report/`.

## Dataset Configuration Template

[configs/current-server.json](configs/current-server.json) provides portable input-path templates for seven datasets and five quantizers. The examples use `data/<dataset>/` and `work/<dataset>/<quantizer>/` at the repository root. Prepare the referenced files and adjust paths and cache profiles before execution. The files themselves are supplied separately.

To convert another compatible catalogue without starting its controllers:

```bash
remora-bench import-config \
  --source /path/to/existing-suite/datasets \
  --output configs/imported-server.json
```

The new runner shares the frozen optimized search, storage, cache, and timing kernels. Its portable orchestration replaces dataset-specific controllers. It does not reproduce every historical adaptive selection decision or reuse historical timing values.

## Source Layout

```text
native/benchmark/    Frozen optimized search, timers, counters, caches, and native tools
native/core/         Native primary and REMORA model readers and scoring support
native/include/      SIMD and model interfaces
python/remora_bench/
  config.py          Configuration, grid, CPU placement, and input checks
  session.py         Persistent native process and measured-point protocol
  runner.py          Serial screening, repeats, diagnostics, recovery
  selection.py       Existing measured recall-bin/Pareto selection helpers
  report.py          Aggregates, speedups, memory/index bytes, visit matching
  plot.py            Dataset-panel curves and memory bars
  catalog.py         Existing-config conversion
configs/             Portable example and existing-server input references
docs/                Timing, cache, and report definitions
vendor/              Required upstream headers and licenses
```

Dataset files, trained models, result CSVs, binaries, and training/build controllers are excluded. [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json) records extraction sources and adaptations. [VALIDATION.json](VALIDATION.json) records the build and small-fixture validation; those timings are not experimental results.

## License

The source-project [MIT license](LICENSE) is retained. Bundled dependencies retain their respective licenses under `vendor/`.
