# REMORA Performance Tests

This package measures graph-search performance for primary quantizers and their residual variants. It includes the optimized native benchmark, cache preparation, parameter screening, repeat measurements, memory statistics, result aggregation, visit-count matching, and plots.

Supported primary families are **OPQ-PQ, QAQ, Extended RaBitQ, SAQ, and LeanVec-OOD**. The optimized residual path expects eight 8-bit groups, or **64 bits per vector**. Ordinary 64-bit residual models can use the same runner and native scoring path.

## Measurement Protocol

The evaluation follows [REMORA.pdf, Section 6.1](../REMORA.pdf#page=9):

- Eight query workers pinned to eight distinct physical cores, with one query per worker and no intra-query parallelism.
- A 256 GiB memory budget for each search process.
- A fixed set of 10,000 held-out test queries, excluded from model training, graph construction, and cache-content selection.
- Three runs under the same configuration, reporting the mean across the three runs.
- Query timing that includes lookup-table preparation, scoring, graph traversal, candidate selection, and, when enabled, FP32 vector I/O and exact reranking.

The platform uses Ubuntu 24.04.1 LTS, two Intel Xeon Platinum 8558 processors, and NVMe SSD storage. Methods are timed sequentially, without concurrent training, encoding, graph construction, or other retrieval benchmarks from the pipeline.

Use `timing_mode: "online"`. Report Recall@10, QPS, P95 latency, mean visited nodes per query, compressed-index size, and peak resident set size (RSS). See [Timing and Metrics](docs/TIMING.md).

## Install and Build

Requirements: Linux x86-64 with the AVX-512 instructions used by the native kernels, Python 3.9+, CMake 3.17+, a C++20 compiler, glog, fmt, gflags, and pthreads. The Python runner uses the standard library. Matplotlib is optional for plots.

Run the following commands from the repository's `performance/` directory.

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

Sweep beam capacity `L` and reranking depth `R`. Evaluate compressed-only retrieval and FP32 reranking of the final beam's top-`R` candidates. Ground-truth neighbors and exact reranking use FP32 inner-product scores.

For each primary quantizer, controlled comparisons fix the primary representation, graph topology, query splits, entry point, stopping rule, and search parameter grid. At each Recall@10 target, select the fastest measured configuration meeting the target, without interpolation.

Coverage uses actual measured recalls. Run each configuration on the full test query set three times.

## Caches and Memory

Use `cache.mode: "all-fp32"` when all reranking vectors fit. Use `"profiled-fp32"` with `source` pointing to a prepared sample-query cache for larger collections. Graph storage can be `resident`, `disk`, or `auto`. The benchmark uses the original graph entry and preserves adjacency order.

Vanilla and REMORA share the exact-reranking backend and cache policy. Keep graph adjacency in DRAM when it fits within the budget; otherwise, store it on SSD and cache it in DRAM. Cache profiles use auxiliary queries, separate from held-out test queries. See [Cache Configuration](docs/CACHE.md).

Each variant uses the same 256 GiB process budget. Include graph storage, primary and residual codes, codebooks and transforms, caches, and runtime allocations in memory accounting.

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
remora-bench plot --root work/performance --policy mean
remora-bench matched-visits --root work/performance
```

The report and figures use the mean across three runs of each configuration. P95 latency is computed for each run and then averaged across the three runs.

Equal-recall speedups use the fastest measured configuration reaching each target, without interpolation. Search-work comparisons match recall and throughput, then compare mean visited nodes per query. The main-text comparison uses T2I-1M at 90% Recall@10. The extended comparisons use 90% on the other workloads and 70% on T2I-1B. Reports retain each method's actual recall, QPS, and search parameters.

Plots combine quantizers in dataset panels. They include QPS–Recall, P50/P95/P99–Recall, and memory composition. PDF, SVG, PNG, and plotting-point CSV outputs are generated under `report/`.

## Dataset Configuration Template

[configs/current-server.json](configs/current-server.json) provides portable input-path templates for the six main-evaluation datasets and T2I-10M from the extended evaluation, with five quantizers for each dataset. The examples use `data/<dataset>/` and `work/<dataset>/<quantizer>/` at the repository root. Prepare the referenced files and adjust paths and cache profiles before execution. The files themselves are supplied separately.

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
