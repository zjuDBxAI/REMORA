# REMORA

REMORA adds compact residual codes to compressed graph search. It combines query-aware initialization with search-conditioned training to refine the scores used during traversal. The primary codes and graph remain fixed while REMORA learns its residual representation.

This release supports **OPQ-PQ, QAQ, Extended RaBitQ, SAQ, and LeanVec-OOD**. It includes graph preprocessing, residual training and encoding, retrieval, and performance evaluation. 

[Paper](REMORA.pdf) | [Download source](https://github.com/zjuDBxAI/REMORA/archive/refs/heads/main.zip)

Follow the five modules below. Run all commands from the repository root.

1. [Environment Preparation](#1-environment-preparation)
2. [Dataset Preparation](#2-dataset-preparation)
3. [Graph Construction](#3-graph-construction)
4. [The REMORA Method](#4-the-remora-method)
5. [Performance Evaluation](#5-performance-evaluation)

```text
method/          REMORA training, encoding, graph tools, and retrieval
performance/     Performance runner, native benchmark, reporting, and plots
configs/         Shared training and evaluation examples
data/            Dataset embeddings and primary artifacts supplied by the user
work/            Generated graphs, residual models, and evaluation results
```

## 1. Environment Preparation

### Get the Code

```bash
git clone https://github.com/zjuDBxAI/REMORA.git
cd REMORA
```

### Install Dependencies

Use Linux x86-64, Python 3.9+, CMake 3.17+, and a C++20 compiler. The native kernels use AVX-512. Training, encoding, and retrieval run on the CPU. GPU nearest-neighbor preprocessing requires CUDA-enabled Faiss.

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake python3-dev python3-venv \
  libgoogle-glog-dev libfmt-dev libgflags-dev libboost-dev

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./method -e './performance[plot]'

export REMORA_ROOT="$PWD"
export REMORA_DATA_ROOT="$REMORA_ROOT/data"
```

For CPU nearest-neighbor computation, install the CPU Faiss extra:

```bash
python -m pip install -e './method[knn]'
```

For GPU computation, use a CUDA-enabled Faiss distribution that provides `GpuIndexFlatIP`. Choose one Faiss distribution for the environment. The CPU extra installs `faiss-cpu`.

### Compile the Native Tools

```bash
cmake -S method -B method/build -DCMAKE_BUILD_TYPE=Release
cmake --build method/build -j 4

cmake -S performance -B performance/build -DCMAKE_BUILD_TYPE=Release
cmake --build performance/build -j 4
```

Add `-DCMAKE_PREFIX_PATH=/path/to/environment` for dependencies installed under a custom prefix. For a separate Boost installation, add `-DBoost_INCLUDE_DIR=/path/to/boost/include` to the method build.

## 2. Dataset Preparation

### Obtain the Embeddings

REMORA takes embedding matrices as input. The main evaluation uses T2I-1M, WebVid-2.5M, RS5M, LAION-10M, T2I-100M, and T2I-1B. The extended evaluation also includes T2I-10M. The prepared datasets have the following gallery sizes and dimensions:

| Dataset | Gallery vectors | Dimension | Dataset or preparation source |
|---|---:|---:|---|
| T2I-1M | 1,000,000 | 200 | [Big ANN T2I](https://big-ann-benchmarks.com/neurips21.html) |
| T2I-10M | 10,000,000 | 200 | [Big ANN T2I](https://big-ann-benchmarks.com/neurips21.html) |
| T2I-100M | 100,000,000 | 200 | [Big ANN T2I](https://big-ann-benchmarks.com/neurips21.html) |
| T2I-1B | 1,000,000,000 | 200 | [Big ANN T2I](https://big-ann-benchmarks.com/neurips21.html) |
| WebVid-2.5M | 2,505,000 | 512 | [Prepared embeddings](https://github.com/matchyc/RoarGraph/blob/main/prepare_data.sh), [WebVid](https://github.com/m-bain/webvid) |
| RS5M | 4,828,191 | 512 | [RS5M](https://github.com/om-ai-lab/RS5M) |
| LAION-10M | 10,004,480 | 512 | [RoarGraph embedding preparation](https://github.com/matchyc/RoarGraph/blob/main/prepare_data.sh) |

Reuse the prepared embeddings when available. For newly extracted embeddings, record the encoder, preprocessing, row order, and query splits. T2I subsets can be taken from a larger gallery. Update the matrix header and compute ground truth against the selected gallery and its current vector IDs.

### Arrange the Files

The examples use T2I-1B with OPQ-PQ:

```text
data/T2I-1B/
  base.fbin
  query.build.fbin
  query.train-validation.fbin
  query.test.fbin
  truth.top100.ibin
  primary/opq-pq/
    model.bin
    codes.bin
```

An `fbin` matrix starts with the row count and dimension as little-endian `uint32` values, followed by row-major FP32 vectors. An `ibin` ID matrix uses the same header followed by `uint32` IDs. Performance evaluation also accepts ground-truth files with an FP32 distance matrix appended after the IDs. See [File Formats](method/docs/FORMATS.md).

Use `query.build.fbin` for graph construction and cache profiling. Draw **10,000 training queries and 10,000 disjoint validation queries** from these auxiliary queries. Put the training queries first in `query.train-validation.fbin`, followed by validation queries. Estimate the query second moment `W_Q` from the training queries. Use a fixed set of **10,000 held-out test queries** in `query.test.fbin`. Test queries are excluded from training, graph construction, and cache-content selection. Compute their ground truth from the original FP32 gallery.


## 3. Graph Construction

Reuse a compatible graph or run the steps below. The example builds one primary graph that is shared by Vanilla and REMORA retrieval.

### Export Reconstructions and Transform Queries

```bash
method/build/remora_primary_export \
  --primary-kind opq-pq \
  --primary-model data/T2I-1B/primary/opq-pq/model.bin \
  --primary-codes data/T2I-1B/primary/opq-pq/codes.bin \
  --queries data/T2I-1B/query.build.fbin \
  --out-base work/T2I-1B/opq-pq/graph/base.scorer.fbin \
  --out-queries work/T2I-1B/opq-pq/graph/queries.scorer.fbin \
  --threads 32
```

### Compute Construction Neighbors

```bash
remora knn --backend gpu \
  --base work/T2I-1B/opq-pq/graph/base.scorer.fbin \
  --queries work/T2I-1B/opq-pq/graph/queries.scorer.fbin \
  --topk 100 --devices 0 1 2 3 4 5 6 7 \
  --threads 8 --block-rows 64000000 --query-batch-size 1024 \
  --output work/T2I-1B/opq-pq/graph/knn
```

Database blocks are distributed across the selected GPUs. Each GPU computes FP32 scores and retains local top-100 candidates. The CPU merges them across GPUs and blocks to obtain global construction neighbors. Set `--devices` for the available GPUs. The original GPU scanner reserves 96 GiB of host-memory headroom; adjust `--min-headroom-gib` for the machine and workload.

For CPU preprocessing, use `--backend cpu --threads 32` and omit `--devices`. Both backends save completed database-block checkpoints. Repeat the same command to continue an interrupted scan.

### Build RoarGraph

Read the construction-query count from the file header, then build the graph:

```bash
REMORA_BUILD_QUERY_COUNT=$(python -c 'import struct; print(struct.unpack("<I", open("data/T2I-1B/query.build.fbin", "rb").read(4))[0])')

method/build/remora_graph_build \
  --primary-kind opq-pq \
  --primary-model data/T2I-1B/primary/opq-pq/model.bin \
  --primary-codes data/T2I-1B/primary/opq-pq/codes.bin \
  --queries data/T2I-1B/query.build.fbin \
  --query-start 0 --query-limit "$REMORA_BUILD_QUERY_COUNT" \
  --knn work/T2I-1B/opq-pq/graph/knn/knn.ids.ibin \
  --topk 100 --M_pjbp 40 --L_pjpq 500 --threads 192 \
  --disable-ji \
  --projected-checkpoint-dir work/T2I-1B/opq-pq/graph/checkpoint \
  --graph work/T2I-1B/opq-pq/graph/primary.graph \
  --summary work/T2I-1B/opq-pq/graph/build-summary.json
```

NVIDIA H100 GPUs compute FP32 inner products and local top-100 neighbors for blocks of database vectors. The CPU merges these lists into global top-100 neighbors. The builder links auxiliary queries to database vectors and projects connections through query nodes. Connectivity enhancement uses beam searches with indexed vectors to select neighbors from visited candidates. Offline graph construction uses up to 192 CPU threads across 96 physical cores. Vanilla and REMORA reuse the resulting graph and entry point. See [Graph Construction Details](method/docs/GRAPH_BUILD.md).

## 4. The REMORA Method

### Train the Residual Model

```bash
remora train \
  --config configs/train.json \
  --output work/T2I-1B/opq-pq/remora \
  --native-dir method/build
```

REMORA forms residuals from the original vectors and score-equivalent primary reconstructions. Query-aware alignment and balanced product coding initialize the residual representation. For each training query and beam width in **{50, 75, 100, 125, 150, 200}**, run an independent search using **primary scores plus the initialized REMORA corrections**. Record the final beam as the candidate pool and keep its membership fixed throughout refinement.

The main evaluation uses **fixed rotation**, eight residual groups, and 256 codewords per group. Training runs for **four epochs**. Each epoch updates shared codebooks by full-gradient descent with backtracking, then updates eligible assignments group by group. Assignment updates are limited to at most **300,000 observed vectors with the largest supervision weights `m_i`**. Select the checkpoint with the highest Top-10 set overlap on fixed validation pools, breaking ties by lower candidate-centered MSE. See [Implementation Details](method/docs/IMPLEMENTATION.md).

### Encode the Database

```bash
remora encode --training-root work/T2I-1B/opq-pq/remora
remora inspect --model work/T2I-1B/opq-pq/remora/deployment/model.npz
```

Deployment produces `model.npz`, `online.bin`, and `side.bin`. Observed vectors retain their selected checkpoint indices. Unobserved vectors retain their initialized indices. All codes use the selected shared codebooks and decoder. At 64 bits, the code file has a 48-byte header plus eight bytes per vector. Shared transforms and codebooks are stored separately. Encoding resumes from completed batches.

### Run Retrieval

```bash
method/build/remora_search \
  --primary-kind opq-pq \
  --primary-model data/T2I-1B/primary/opq-pq/model.bin \
  --primary-codes data/T2I-1B/primary/opq-pq/codes.bin \
  --graph work/T2I-1B/opq-pq/graph/primary.graph \
  --base data/T2I-1B/base.fbin --queries data/T2I-1B/query.test.fbin \
  --ji-model work/T2I-1B/opq-pq/remora/deployment/online.bin \
  --ji-codes work/T2I-1B/opq-pq/remora/deployment/side.bin \
  --beam 200 --topk 10 --rerank 100 --threads 8 \
  --output work/T2I-1B/opq-pq/search/remora
```

This writes result IDs and scores. Set `--rerank 0` for compressed-only retrieval. For Vanilla, omit the two `--ji-*` options and use a separate output prefix. Both variants search the same graph.

## 5. Performance Evaluation

### Configure and Run

Follow the experimental setup in [REMORA.pdf, Section 6.1](REMORA.pdf#page=9). The paper evaluates T2I-1M, WebVid-2.5M, RS5M, LAION-10M, T2I-100M, and T2I-1B on Ubuntu 24.04.1 LTS with two Intel Xeon Platinum 8558 processors and NVMe SSD storage.

Online retrieval uses **eight query workers on a fixed set of eight physical cores**, with one query per worker and no intra-query parallelism. Each search process has a **256 GiB memory budget** and evaluates **10,000 held-out test queries**. Run methods sequentially, without concurrent training, encoding, graph construction, or other retrieval benchmarks from the pipeline. Repeat each configuration three times.

Configure the primary quantizer and its REMORA variant in [configs/performance.json](configs/performance.json). Controlled comparisons keep the primary representation, graph topology, query splits, entry point, stopping rule, and search parameter grid fixed. Test queries are excluded from training, graph construction, and cache-content selection.

For the T2I-1B example, prepare the profiled FP32 cache in `work/T2I-1B/opq-pq/cache/` before running the benchmark. Follow [Cache Configuration](performance/docs/CACHE.md) and use the auxiliary query file for profiling.

```bash
remora-bench plan --config configs/performance.json --native-dir performance/build

remora-bench run \
  --config configs/performance.json \
  --native-dir performance/build \
  --output work/T2I-1B/opq-pq/performance
```

For the end-to-end evaluation in Section 6.2, sweep beam capacity `L` and reranking depth `R`. Evaluate compressed-only retrieval and FP32 reranking of the final beam's top-`R` candidates. At each Recall@10 target, select the fastest measured configuration meeting that target, without interpolation.

Vanilla and REMORA use the same exact-reranking backend and cache policy. Keep graph adjacency in DRAM when it fits within the budget; otherwise, store it on SSD and cache it in DRAM. Configure graph placement and FP32-vector caching as described in [Cache Configuration](performance/docs/CACHE.md), including cache memory in the process budget.

### Timing and Metrics

Section 6.1 includes **lookup-table preparation, scoring, graph traversal, and candidate selection** in query timing. When exact reranking is enabled, timing also includes **FP32 vector I/O and exact scoring**. Ground-truth neighbors and exact reranking both use FP32 inner-product scores. Use `timing_mode: "online"` for this timing boundary.

Report **Recall@10, QPS, and P95 latency**, together with the mean number of visited nodes per query, compressed-index size, and peak resident set size (RSS). Repeat each retrieval benchmark three times under the same configuration and report the mean across the three runs. See [Timing Definitions](performance/docs/TIMING.md) and [Report Definitions](performance/docs/REPORTS.md).


### Monitor Progress

```bash
watch -n 10 remora-bench status --root work/T2I-1B/opq-pq/performance
```

Rerun the same command to reuse completed points. Each session stores its command, log, memory allocation, raw measurements, and completion markers. For all datasets and quantizers, add cases to the config or adapt the [seven-dataset configuration template](performance/configs/current-server.json).

The source-project [MIT license](LICENSE) and bundled dependency licenses are retained. Dataset files, trained models, measured results, and build artifacts are supplied separately.
