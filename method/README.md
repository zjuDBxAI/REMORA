# REMORA

REMORA refines compressed graph search with compact residual codes. It combines query-aware residual initialization with search-conditioned training to improve score differences among competing candidates. The primary representation and search graph stay fixed during REMORA training and retrieval.

This release provides the method implementation: offline nearest-neighbor computation, RoarGraph construction, residual training, database encoding, and CPU graph search. It supports OPQ-PQ, QAQ, Extended RaBitQ, SAQ, and LeanVec-OOD. The default residual budget is **64 bits per vector**, stored as eight one-byte code indices.

## Framework

The workflow has three stages:

1. **Prepare the graph.** Reuse an existing graph or construct one from primary codes and auxiliary queries. The preprocessing tools support exhaustive FP32 nearest-neighbor computation on CPUs or multiple GPUs.
2. **Train the residual representation.** Initialize residual codebooks with a query-aware transform. Collect candidate pools using the primary scores plus initialized REMORA corrections. Refine the shared codebooks and code assignments with a candidate-centered objective and support-adaptive regularization.
3. **Search with refined scores.** Prepare the query lookup tables once. Add residual corrections to primary scores during graph traversal. Return compressed-search results directly or rerank selected candidates with FP32 vectors.

The main evaluation uses **fixed rotation**: the alignment stays fixed, and the additional rotation is the identity. It uses eight groups with 256 codewords each, for a 64-bit residual code. See [Implementation Details](docs/IMPLEMENTATION.md) for the training objective, checkpoint selection, and final encoding policy.

## Prerequisites

| Component | Requirement |
|---|---|
| Operating system | Linux on x86-64 |
| Python | 3.9 or later |
| Python runtime | NumPy and CPU PyTorch |
| Native build | CMake 3.17 or later, a C++20 compiler, and OpenMP |
| Native dependencies | glog, fmt, and gflags |
| Graph construction | Boost headers |
| CPU nearest neighbors | Faiss with AVX-512 support and threadpoolctl |
| GPU nearest neighbors | CUDA-enabled Faiss and compatible NVIDIA GPUs |

The native quantizer adapters and graph kernels use CPU SIMD instructions, including AVX-512. CUDA is optional: REMORA training, encoding, and online search run on the CPU.

### Install Native Dependencies

On Ubuntu, install the development packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake python3-dev python3-venv \
  libgoogle-glog-dev libfmt-dev libgflags-dev libboost-dev
```

### Set Up the Python Environment

Run the following commands from the repository's `method/` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For CPU nearest-neighbor preprocessing, install the optional dependencies:

```bash
python -m pip install -e '.[knn]'
```

For GPU preprocessing, use a CUDA-enabled Faiss installation that provides `GpuIndexFlatIP`. Keep one Faiss Python distribution in the environment; the CPU extra above installs `faiss-cpu`.

### Compile the Native Tools

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

The build produces:

| Tool | Purpose |
|---|---|
| `libremora_primary_cpu.so` | Primary-code decoding and score evaluation for training |
| `remora_capture` | Candidate-pool collection with initialized REMORA traversal |
| `remora_primary_export` | Primary reconstructions and transformed construction queries |
| `remora_graph_build` | RoarGraph construction from primary codes and query neighbors |
| `remora_fp_graph_build` | RoarGraph construction from FP32 vector files |
| `remora_search` | Compressed graph search with optional exact reranking and caches |

For dependencies under a custom prefix, add `-DCMAKE_PREFIX_PATH=/path/to/environment`. For a separate Boost installation, add `-DBoost_INCLUDE_DIR=/path/to/boost/include`. Use `-DREMORA_BUILD_GRAPH=OFF` when reusing existing graphs and building only the training and search tools.

## Data and Configuration

Prepare the following inputs. Dataset files and trained primary quantizers are supplied separately.

| Input | Description |
|---|---|
| `base.fbin` | Original FP32 database vectors |
| Primary model and codes | A frozen quantizer in the supported project export format |
| `graph.index` | A RoarGraph graph with its stored entry point and adjacency lists |
| `query.train-validation.fbin` | Training queries followed by validation queries |
| `query.test.fbin` | Held-out queries used for retrieval |
| `query.build.fbin` | Auxiliary queries for optional graph construction or cache profiling |

The training and validation queries are drawn from the auxiliary queries used during graph preprocessing. Use 10,000 training queries, 10,000 disjoint validation queries, and a separate set of 10,000 held-out test queries. Estimate `W_Q` from the training queries. Test queries are excluded from training, graph construction, and cache-content selection.

An `fbin` file starts with two little-endian `uint32` values: the number of rows and the dimension. The remaining data is a row-major FP32 matrix. Neighbor and result `ibin` files use the same header followed by `uint32` IDs. See [File Formats](docs/FORMATS.md) for the graph and code layouts.

### Supported Primary Quantizers

| Quantizer | Training configuration: `method` | Native CLI: `--primary-kind` | Input format |
|---|---|---|---|
| OPQ-PQ | `opq-pq` | `opq-pq` | `GPRIM01` model and `GPCOD01` codes |
| QAQ | `qaq` | `qaq` | `GPRIM01` model and `GPCOD01` codes |
| Extended RaBitQ | `rabitq` | `extended-rabitq` | `RBQROAR1` artifact |
| SAQ | `saq` | `saq` | SAQ model and `SAQCODE1` codes |
| LeanVec-OOD | `leanvec-ood` | `leanvec-ood` | `GPRIM01` model and `GPCOD01` codes |

These are the export formats used by this implementation. Primary quantizer training is performed by the corresponding method. For SAQ residual training, also set `scorer_reconstruction` to the validated scorer-space FP32 reconstruction file. For RaBitQ, `model` and `codes` normally reference the same artifact.

### Configure Training

Edit [examples/train_config.json](examples/train_config.json) to point to your inputs. Paths inside the JSON file are resolved relative to that file. For the supplied example, place the inputs under `input/` at the source root.

The main settings are:

| Setting | Default | Meaning |
|---|---|---|
| `method` | `opq-pq` | Primary quantizer adapter |
| `bits` | `64` | Residual payload bits per vector |
| `threads` | `32` in the example | CPU threads for training and encoding |
| `train_queries` | `10000` | Queries used for alignment and candidate training |
| `validation_queries` | `10000` | Disjoint queries used for checkpoint selection |
| `beams` | `[50, 75, 100, 125, 150, 200]` | Beam widths for candidate-pool collection |
| `fit_rows` | `100000` | Database sample size for initialization |
| `epochs` | `4` | Search-conditioned training epochs |
| `full_sweeps` | `0` | Assignment updates take place within each training epoch |
| `recoding_budget` | `300000` | Maximum observed vectors eligible for assignment updates |

Use distinct training, validation, and test queries. The training interface consumes the first `train_queries + validation_queries` rows of its query file. It estimates the query metric from training rows only. Held-out test queries and retrieval ground truth are not training inputs.

For each query and beam width, collect the final beam using the initialized REMORA scorer. Keep these candidate pools fixed. The centered loss fits all candidate pairs within each pool. Support-adaptive geometric regularization uses each vector's query supervision weights.

Before the first epoch, select up to 300,000 observed vectors in descending order of supervision mass `m_i`. Each epoch updates the shared codebooks with full-gradient descent and backtracking, then updates the eligible assignments group by group. Recompute pool means after each group and retain its update when the complete loss does not increase.

Select the initialization or epoch checkpoint with the highest Top-10 set overlap on fixed validation pools. Break ties by lower centered MSE. Observed vectors keep their checkpoint indices. Unobserved vectors keep their initialized indices. Both use the selected shared codebooks and decoder during retrieval.

## Graph Construction

Skip this step when a compatible graph already exists. Otherwise, follow [Graph Construction](docs/GRAPH_BUILD.md):

1. Export primary reconstructions and transform auxiliary queries with `remora_primary_export`.
2. Compute global top-100 construction neighbors with `remora knn` on a CPU or multiple GPUs.
3. Run `remora_graph_build --disable-ji` to construct the primary graph.

NVIDIA H100 GPUs compute FP32 inner products and local top-100 neighbors over database blocks. The CPU merges the lists, builds the bipartite query–vector graph, and projects it into indexed-vector links. Connectivity enhancement uses indexed-vector beam searches to select neighbors from visited candidates. Offline graph construction uses up to 192 CPU threads across 96 physical cores.

Set `graph` in the training configuration to the resulting graph. Use the same graph and primary codes for primary-only and REMORA retrieval.

## Training and Encoding

Train one residual model:

```bash
remora train \
  --config examples/train_config.json \
  --output work/remora \
  --native-dir build
```

Encode the database with the selected model:

```bash
remora encode --training-root work/remora
```

The deployment directory contains:

```text
work/remora/deployment/
  model.npz     Training model and shared parameters
  online.bin    Native lookup-table model
  side.bin      Packed residual code indices
```

At the default budget, `side.bin` contains a 48-byte header and eight bytes per database vector. Shared transforms and codebooks are stored separately.

Inspect a model or export its native representation:

```bash
remora inspect --model work/remora/deployment/model.npz

remora export \
  --model work/remora/selected/model.npz \
  --output work/online.bin
```

Completed preparation and training stages are reused when the inputs and configuration match. Database encoding resumes from completed batches. An interrupted refinement stage restarts from initialization. See [Progress and Recovery](docs/IMPLEMENTATION.md#progress-and-recovery) for the relevant files and recovery boundaries.

## Retrieval

Run compressed-only REMORA search:

```bash
build/remora_search \
  --primary-kind opq-pq \
  --primary-model input/primary_model.bin \
  --primary-codes input/primary_codes.bin \
  --graph input/graph.index \
  --base input/base.fbin \
  --queries input/query.test.fbin \
  --ji-model work/remora/deployment/online.bin \
  --ji-codes work/remora/deployment/side.bin \
  --beam 200 --topk 10 --rerank 0 --threads 8 \
  --output work/results/remora
```

The command writes `work/results/remora.ids.ibin` and `work/results/remora.scores.fbin`. For primary-only retrieval, omit `--ji-model` and `--ji-codes` and choose a separate output prefix. The `ji` option names retain compatibility with the existing native interface.

Set `--rerank 100` to score the top 100 candidates from the method's own final queue against original FP32 vectors. The `--base` file is required for metadata even with `--rerank 0`; compressed-only search does not fetch FP32 reranking vectors.

### SSD Storage and Caches

Use `--graph-storage resident` for memory-mapped graph adjacency, or `--graph-storage ssd` for SSD adjacency access. The default is `resident`.

To build and load a sample-query FP32 reranking cache, append:

```text
--cache-queries input/query.build.fbin
--cache-directory work/cache
--cache-rows 100000
--cache-profile-queries 1000
```

Cache profiling uses primary-only traversal. Choose profiling queries separately from held-out test queries. To load an existing adjacency-cache profile, provide `--adjacency-cache-directory` and `--adjacency-cache-mib`.

Keep adjacency in DRAM when it fits within the budget; otherwise, store it on SSD and cache it in DRAM. Account for graph pages, primary codes, residual codes, shared models, cached vectors, ID mappings, and worker buffers. Vanilla and REMORA share the reranking backend and cache policy. For the paper's 256 GiB, eight-worker measurements, use the [performance evaluation package](../performance/README.md).

## Source Layout

```text
python/remora/
  model.py, optimization.py     Alignment, codebooks, and numerical routines
  pools.py, product.py          Candidate pools and centered training objective
  primary.py                   Primary decoder and score-consistency adapter
  training.py, pipeline.py      Training, validation, and streaming encoding
  storage.py                   Packed residual codes and native model export
  graph_knn_cpu.py              Exhaustive CPU nearest-neighbor scan
  graph_knn_gpu.py              Blocked multi-GPU scan and CPU merging
  cli.py, graph_cli.py          Single-model and preprocessing commands
native/
  graph/                       RoarGraph construction and primary export
  include/ours/                Lookup-table, SIMD, and integration interfaces
  src/                         Native scoring, pool capture, I/O, and search
vendor/                        Required upstream headers and licenses
examples/                      Training configuration
docs/                          Graph construction, formats, implementation notes
```

The low-level C++ integration interface is [ji_online.h](native/include/ours/ji_online.h). Each worker prepares its own query context and uses `Correction` or `ComputeCorrectionsBatch` during traversal. Shared model parameters remain read-only.

This source package excludes experiment queues, parameter sweeps, ablation drivers, performance-measurement scripts, plots, datasets, trained models, and build artifacts.

## Documentation and Validation

- [Graph Construction](docs/GRAPH_BUILD.md): CPU/GPU preprocessing and graph-builder commands.
- [File Formats](docs/FORMATS.md): data, primary-code, graph, and residual layouts.
- [Implementation Details](docs/IMPLEMENTATION.md): training semantics, deployment policy, and recovery.
- [Validation Record](VALIDATION.json): native build, CPU workflow, and numerical consistency checks. GPU device execution was not available in the validation container.
- [Source Provenance](SOURCE_PROVENANCE.json) and [File Manifest](MANIFEST.json): extraction sources and file checksums.

## License and Acknowledgments

The root [MIT license](LICENSE) is retained from the source project. Bundled RaBitQ, SAQ, robin-map, and other third-party headers retain their respective licenses under `vendor/`.

Graph preprocessing uses the RoarGraph implementation from the source project. Primary scoring adapters use the corresponding quantizer implementations and export formats. The provenance record identifies the original source files and the changes made for this standalone release.
