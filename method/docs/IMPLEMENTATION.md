# Implementation Details

This document describes the packaged **Full/fixed-R** workflow. The primary codes and graph are fixed inputs. Training learns shared residual codebooks and discrete assignments. The extra rotation `O` remains the identity.

## Query-Aware Initialization

The primary adapter reconstructs each sampled database vector in the original embedding space. The residual is the original vector minus this reconstruction.

The query metric `W_Q` is the uncentered second moment of the training queries. Validation queries do not contribute to it. The alignment uses relative spectral floors of `1e-6`. The effective dimension is computed from the unpadded spectrum; appended zero-weight dimensions do not contribute.

Codebooks are initialized with balanced product grouping and Lloyd updates. Each group has 256 codewords and contributes one byte per vector. The `bits` setting supports whole-byte budgets from 8 to 1024 bits.

## Candidate-Pool Collection

The pipeline first prepares a 64-bit reference initialization. It encodes the database and collects candidate pools with **primary scores plus initialized REMORA64 corrections**. The reference collection budget remains 64 bits even when the requested final model uses another budget.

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

The default workflow performs three refinement epochs. Each epoch updates the shared codebooks by full-gradient descent with backtracking. It then updates assignments group by group. A proposed group update is retained only if the full objective does not increase.

Assignment updates during these epochs are limited to a subset of training-observed vectors. The subset is chosen once by descending initial weighted centered-error energy, with a default budget of 20,000 vectors. The objective still includes all training-observed vectors.

After the epochs, the pipeline restores the best checkpoint. It freezes the codebooks and performs three assignment-only sweeps over all training-observed vectors. These sweeps also participate in checkpoint selection.

Validation measures Top-10 set overlap within each fixed validation pool. The pipeline averages the overlap fractions across pools. This is a within-pool selection metric, distinct from global retrieval Recall@10. A checkpoint replaces the current best only when its overlap is strictly higher. Ties keep the earlier checkpoint; centered MSE is recorded separately.

The numerical helper module retains routines for projected rotation updates. The default training path does not call them.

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
