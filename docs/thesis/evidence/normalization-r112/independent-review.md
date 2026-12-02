# Independent retained-array review

**Passed. No model was loaded or executed by the reviewer.**

The independent script uses NumPy and scalar geometry arithmetic without importing the diagnostic's summarization or probe helpers. It verifies six raw-array hashes, all 32 frozen rows and 31 fixed anchors, sigmoid scores, original-image box clipping and reference overlaps, corner unpadding, three fixed pair margins, all-anchor cutoff crossings, and stored-output parity against the original saved arrays. Execution counters and restoration receipts are internally consistent; this is a review of the retained record, not a second observation of the run.

The largest independent sigmoid discrepancy is 8.07e-08; the largest overlap discrepancy is 0; corner-unpadding discrepancy is 0 px. Stored parity maxima across the nine images are 0.000579833984 px and 2.12192535e-05 probability units.

## Decision-relevant observations

| Fixed candidate | Stored → batch score | Stored → batch reference IoU | Meaning |
|---|---:|---:|---|
| new_000087/R048 (miss) | 0.238186 → 0.359839 | 0.884868 → 0.869501 | Crosses the score cutoff upward |
| new_000008/R036 (partial_control) | 0.281282 → 0.236479 | 0.583600 → 0.599371 | A detected control candidate crosses downward |
| new_000058/R020 (miss) | 0.182423 → 0.144270 | 0.510228 → 0.464750 | Loses the required overlap |
| new_000086/R057 (miss) | 0.259713 → 0.342581 | 0.541166 → 0.472489 | Loses the required overlap |
| new_000089/R049 (duplicate_extra) | 0.329088 → 0.241462 | 0.510923 → 0.478299 | The duplicate candidate crosses downward |

These responses are mixed. In particular, a favorable suppression-pair ranking change can coexist with a box that fails the overlap criterion. The no-geometry case remains without an eligible candidate. The evidence does not support promoting direct batch-statistics inference; it supports retaining ordinary inference and deprioritizing this intervention as an immediate fix. It does not rule out a separately designed training-data calibration experiment.

## Limits

- This review recomputes arithmetic from retained arrays; it does not independently observe the earlier execution or re-run the model.
- Recorded state hashes and restoration receipts agree; per-layer observed moments were not recomputed from unavailable activation tensors.
- Fixed-anchor gate/overlap changes and pair margins are not post-suppression detection totals or a deployed accuracy gain.
- The nine reused development images and fixed 4/4/1 batches do not establish generalization or a historical training cause.
- All normalization layers changed together; later-layer moments cannot identify a causal layer.

## Reproduce the arithmetic review

```bash
python scripts/review_normalization_r112.py --repo . --dense /path/to/native-stage-arrays.npz
```
