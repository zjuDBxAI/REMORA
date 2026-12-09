# Graph Construction

The preprocessing tools construct a graph from a frozen primary representation. REMORA training and retrieval then reuse that graph. The commands below perform one preprocessing job at a time.

## Native Tools

The default CMake build provides three offline tools:

- `remora_primary_export`: export scorer-space primary reconstructions and transformed queries.
- `remora_graph_build`: construct RoarGraph from primary codes and query-neighbor lists through the existing compressed-distance interface.
- `remora_fp_graph_build`: use FP32 vector files with the same RoarGraph construction core.

The graph implementation is in `native/graph/index_bipartite.cpp`. Existing decoding and scoring adapters for all five primary families are in `native/graph/primary_decoder.h`. Both are extracted from the source project and retain its graph-construction rules.

## 1. Export Reconstructions and Transform Queries

```bash
build/remora_primary_export \
  --primary-kind opq-pq \
  --primary-model input/primary_model.bin \
  --primary-codes input/primary_codes.bin \
  --queries input/query.build.fbin \
  --out-base work/graph/base.scorer.fbin \
  --out-queries work/graph/queries.scorer.fbin \
  --threads 32 --batch-rows 65536
```

`--primary-kind` accepts `opq-pq`, `qaq`, `extended-rabitq`, `saq`, and `leanvec-ood`. For RaBitQ, `--primary-model` points to the `RBQROAR1` artifact containing the rotation and codes; it normally matches `--primary-codes`. Other families use their model and code files. SAQ export uses the graph builder's code decoder and mean correction.

The outputs are contiguous FP32 matrices in the primary scorer's coordinate space. Queries use the matching primary transform. Inner products in this space correspond to the primary reconstruction. The exporter preserves existing output files by rejecting paths that already exist.

The database reconstruction file occupies `8 + 4 * nodes * scorer_dimension` bytes. Batching bounds the working buffer; it still writes the complete reconstruction. Skip this step when matching reconstructions and transformed queries already exist.

## 2. Compute Exhaustive Nearest Neighbors

The CPU scanner requires Faiss and threadpoolctl:

```bash
python -m pip install -e '.[knn]'
remora knn --backend cpu \
  --base work/graph/base.scorer.fbin \
  --queries work/graph/queries.scorer.fbin \
  --topk 100 --threads 32 \
  --block-rows 1000000 --query-batch-size 1024 \
  --output work/graph/knn
```

The CPU scanner checks that Faiss provides AVX-512 support. The GPU scanner requires a CUDA-enabled Faiss installation. Use one Faiss Python distribution in the environment; the CPU extra above installs `faiss-cpu`.

```bash
remora knn --backend gpu \
  --base work/graph/base.scorer.fbin \
  --queries work/graph/queries.scorer.fbin \
  --topk 100 --devices 0 1 2 3 4 5 6 7 \
  --threads 8 --block-rows 64000000 --query-batch-size 1024 \
  --output work/graph/knn
```

The scanner processes database blocks and partitions each block across the requested GPUs. Each GPU uses FP32 Flat-IP with float16 and TF32 disabled and returns local top-k candidates. The CPU merges the GPU lists and previous blocks into global top-k results. Score ties favor smaller node IDs. The full query-by-database score matrix is never stored.

The GPU scanner reserves 96 GiB of available host memory by default. Adjust this with `--min-headroom-gib` to suit the workload. Database blocks, candidate arrays, and checkpoints also consume host memory. `--threads` controls the CPU merge, while `--devices` selects GPUs.

The output directory contains `knn.ids.ibin`, `knn.scores.fbin`, and `knn.metadata.json`. Progress is written to `knn-progress.json`. Both backends save `knn.checkpoint.npz` after completed database blocks. Rerun the same command with matching inputs to resume; the uncommitted block is recomputed. Use a new output directory when changing inputs, backends, or scan settings. Top-k ID and score arrays are retained for all queries, so memory grows with the query count and k.

## 3. Build the Primary Graph

The example below assumes one million construction queries. Replace `--query-limit` with the actual query count in your neighbor file.

```bash
build/remora_graph_build \
  --primary-kind opq-pq \
  --primary-model input/primary_model.bin \
  --primary-codes input/primary_codes.bin \
  --queries input/query.build.fbin \
  --query-start 0 --query-limit 1000000 \
  --knn work/graph/knn/knn.ids.ibin \
  --topk 100 --M_pjbp 40 --L_pjpq 500 --threads 32 \
  --disable-ji \
  --projected-checkpoint-dir work/graph/checkpoint \
  --graph work/graph/primary.graph \
  --summary work/graph/build-summary.json
```

Pass the same raw construction queries used during export. With `--query-start 0`, `--query-limit` must match the number of rows in the neighbor list. Supply a completed neighbor file; the existing builder computes neighbors on the CPU when this file is missing or empty. `--disable-ji` selects primary-only graph construction. REMORA subsequently trains on this graph, and both retrieval variants reuse it.

Construction performs query-vector bipartite linking, projection, and RoarGraph's enhancement and reverse-edge processing. It then saves the resulting entry point and adjacency. Enhancement adds edges as part of the construction algorithm. The workflow does not invoke separate entry-point replacement or post-build connectivity repair.

`--projected-checkpoint-dir` saves and restores the completed projection. After an interruption during enhancement, construction reloads that projection and restarts the full enhancement stage. It does not resume individual enhancement nodes. Add `--stop-after-projection` to exit after saving the projection, with exit code 130. Choose threads for the available CPU resources; memory still grows with the graph's nodes and edges.

Use the resulting file as `graph` in the training configuration and as `--graph` for `remora_search`. In `examples/train_config.json`, the path to the example output is `../work/graph/primary.graph`.

## Alternative: Build from FP32 Files

To use scorer-space FP32 reconstructions as the distance input:

```bash
build/remora_fp_graph_build \
  --base work/graph/base.scorer.fbin \
  --queries work/graph/queries.scorer.fbin \
  --knn work/graph/knn/knn.ids.ibin \
  --topk 100 --M_pjbp 40 --L_pjpq 500 --threads 32 \
  --graph work/graph/fp-reconstruction.graph
```

This entry point uses FP32 construction distances. The primary-code entry point uses the existing lookup tables, compressed estimators, and anchor caches. Their floating-point accumulation orders can differ, so the resulting graphs need not be byte-identical. Both follow the same graph core and omit separate post-build entry-point adjustment or repair.
