# Implementation Details

This document follows the fixed-rotation configuration in [REMORA.pdf, Sections 3 and 6.1](../../REMORA.pdf#page=6). The primary codes and graph are fixed inputs. Training learns shared residual codebooks and discrete assignments. The extra rotation `O` remains the identity.

## Query-Aware Initialization

The primary adapter reconstructs each sampled database vector in the original embedding space. The residual is the original vector minus this reconstruction.

The query metric `W_Q` is the uncentered second moment of the training queries. Validation queries do not contribute to it. The alignment uses relative spectral floors of `1e-6`. The effective dimension is computed from the unpadded spectrum; appended zero-weight dimensions do not contribute.

Codebooks are initialized with balanced product grouping and Lloyd updates. Each group has 256 codewords and contributes one byte per vector. The `bits` setting supports whole-byte budgets from 8 to 1024 bits.

## Candidate-Pool Collection

The pipeline prepares a query-aware initialization at the configured residual budget. It encodes the database and collects candidate pools with **primary scores plus the initialized REMORA corrections**. Refinement starts from these same codebooks and assignments.

For each training or validation query and each configured beam width, the collector records the final beam. It does not treat all visited nodes as one pool. Pool membership stays fixed during refinement.

The remaining score error is computed from exact FP32 scores, primary scores, and the current residual correction. The candidate-centered loss averages squared deviations from the mean error of each pool. Its pairwise interpretation involves all pairs within that pool.

## Support-Adaptive Regularization

An occurrence of vector `i` in the pool for query `q` and beam `b` contributes `1 / |C_b(q)|`. Contributions are summed across beams for the same query to obtain `w_qi`.

The implementation then computes:

```text
m_i     = sum_q w_qi
n_eff_i = m_i^2 / sum_q w_qi^2
rho_i   = m_i * D_eff / n_eff_i
```

Only training-observed vectors have positive support. Their geometric penalties are added to the centered score loss. The alignment, grouping, padding, support weights, graph, and primary representation stay fixed throughout refinement.

## Refinement and Checkpoint Selection

The evaluation uses 10,000 training queries and 10,000 disjoint validation queries, drawn from the auxiliary queries used during graph preprocessing. Beam widths are 50, 75, 100, 125, 150, and 200. The query second moment is estimated from the training queries. Held-out test queries do not enter initialization, pool collection, or checkpoint selection.

Training runs for four epochs. Before the first epoch, select the observed vectors with the largest supervision masses `m_i`, up to 300,000 vectors. Keep this eligible set fixed. The objective includes all training-observed vectors.

Each epoch updates shared codebooks by full-gradient descent with backtracking. It then updates eligible assignments group by group with the codebooks fixed. Trial assignments hold the current pool means fixed. After applying a group's proposals, recompute the means and retain the update when the complete objective does not increase.

Evaluate the initialization and every epoch on fixed validation pools. Validation computes Top-10 set overlap between the exact and refined rankings within each pool and averages the fractions over pools. Select the highest overlap, breaking ties by lower candidate-centered MSE.

The main evaluation uses fixed rotation: `O` remains the identity. The residual mean, alignment, padding, grouping permutation, support weights, graph, and primary codes stay fixed. Shared codebooks and eligible assignments are the trainable variables.

## Final Encoding and Online Scoring

Captured nodes retain the selected checkpoint's assignments. Nodes outside the captured candidate set receive geometric assignments from the initialization codebooks. The selected final codebooks decode both sets of assignments. Validation-only nodes keep their initial indices because they have no training support.

The encoder follows this deployment policy when streaming through the database. It does not assign every unseen vector to the nearest final codeword.

At query time, the model projects the query and constructs residual lookup tables. A vector's correction is the sum of the entries selected by its residual codes. The default native export omits the node-independent `q^T mu_r` term, which preserves ranking.

`JiOnlineIndex` provides query-context preparation and scalar or batch correction calls. Each worker owns its query context. Shared codebooks and transforms remain read-only.

## Progress and Recovery

| Stage | Progress or completion files | Recovery behavior |
|---|---|---|
| Construction KNN | `knn-progress.json`, `knn.checkpoint.npz`, `knn.metadata.json` | Resume after the last committed database block with matching inputs and scan settings. |
| Primary graph construction | Files under `--projected-checkpoint-dir` and builder log output | Restore the completed projection and restart enhancement from its beginning. |
| Reference initialization encoding | `shared/reference-initialization/encoding-progress.json` | Resume completed database batches. |
| Candidate capture | `shared/capture/capture.log` and per-query-block completion records | Reuse matching completed capture blocks. |
| Shared training preparation | `shared/shared-complete.json` | Reuse completed preparation. |
| Refinement | `selected/progress.json`, `selected/history.json`, `selected/training-complete.json` | Reuse a completed selection stage; interrupted refinement restarts from initialization. |
| Final database encoding | `deployment/encoding-progress.json`, `deployment/completion.json` | Resume completed database batches with matching inputs and checkpoint bindings. |

Run the same command with the same output directory to reuse or resume a supported stage. Use a new output directory when changing bound inputs or training options. Graph enhancement has no per-node recovery, and refinement has no per-epoch recovery.

## Storage and Cache Integration

The search command supports memory-mapped or SSD-backed adjacency. FP32 reranking vectors use a separate storage backend. Sample-query profiling selects hot reranking vectors using primary-only traversal. Existing adjacency-cache profiles can also be loaded.

Cache sizes are explicit parameters. Include the graph, primary codes, residual codes, shared model, vector payloads, ID lookup structures, and per-worker buffers in a memory budget. This release does not bundle the experiment-specific memory-limit scheduler or performance-measurement drivers.
