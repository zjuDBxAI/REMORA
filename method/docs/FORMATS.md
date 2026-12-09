# File Formats

## FP32 and ID Matrices

Both `fbin` and `ibin` files begin with two little-endian `uint32` values: the row count and the dimension. The payload is a contiguous row-major matrix with no padding between rows.

| Extension | Payload type | File size |
|---|---|---|
| `.fbin` | `float32` | `8 + rows * dimension * 4` bytes |
| `.ibin` | `uint32` | `8 + rows * dimension * 4` bytes |

## RoarGraph

The graph file contains:

1. A `uint32` entry-point ID.
2. A `uint32` node count.
3. For each node in ID order, a `uint32` degree followed by that many `uint32` neighbor IDs.

REMORA training and retrieval preserve the entry point, neighbor order, and edges.

SSD search uses a separate `RGDOFF01` sidecar with `uint64` adjacency offsets. The sidecar is bound to the graph's length and modification time. When no offsets file is supplied, `remora_search` creates one beside its output prefix. It leaves the graph file unchanged.

## Primary Quantizers

| Quantizer | Model and code layout |
|---|---|
| OPQ-PQ / QAQ | `GPRIM01\0` model and `GPCOD01\0` codes |
| LeanVec-OOD | `GPRIM01\0` model and `GPCOD01\0` codes, including supported dual-matrix/LVQ records |
| Extended RaBitQ | `RBQROAR1` artifact, scored with the bundled upstream estimator |
| SAQ | SAQ model and `SAQCODE1` codes, scored with the native SAQ adapter |

The generic primary reader supports codebook-based PQ, affine scalar quantization, and the supported LeanVec records. These are project export formats. Other upstream archives require an adapter.

Residual training uses the `basis`, `decode`, and `score` interfaces exposed through `primary.py`. The adapter checks consistency between native scores and the query-independent reconstruction, including a query-common affine offset where required. SAQ residual extraction also reads the validated scorer-space reconstruction supplied as `scorer_reconstruction`.

## REMORA Models and Codes

| File | Contents |
|---|---|
| `model.npz` | Training parameters and shared model state. Historical `JointInnovationModel` field names are retained for compatibility. |
| `online.bin` | `JIONL002` native model: shared inverse transform, grouping, and local codebooks. |
| `side.bin` | `JIRCODE1` version 3: a 48-byte header followed by `G` one-byte indices per vector. |

Every group uses 256 codewords. With `B` residual bits, `G = B / 8`, and the code file occupies `48 + N * G` bytes for `N` vectors. The shared model is stored separately. The default `B = 64` uses eight bytes per vector.

The native scorer also supports legacy version 1/2 code files with word-aligned records. Current training and deployment write version 3. Use `storage.open_codes` for version 3; historical `initialize_side_codes` and `read_side_codes` functions serve the older layouts.
