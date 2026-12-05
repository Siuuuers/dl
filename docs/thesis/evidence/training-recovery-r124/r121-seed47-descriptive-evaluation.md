# R121 seed-47 checkpoint comparison (descriptive only)

Both archived final epoch-200 checkpoints match the SHA-256 in their recovered final receipts and backup manifests. The original training-input pairing failed: 1,050 of 7,200 consumed batches had different image tensor bytes. **This is a comparison of the resulting checkpoints, not an identified effect of the label change or a promotion decision.** The original R121 pairing gate was not modified or passed.

The two checkpoints each saw the same 20 original development images at evaluation. One unfused FP32 forward per model/image with both native heads decoded: **40 forwards**, no warm-up forwards, training, threshold tuning or backward passes. Frozen RGB/255 input, 1280 LetterBox with scale-up off and output 736×1280; pinned native selection/suppression and strict confidence >0.25; fixed post-clipping score and corner rules. Identical predictions were scored separately against R116 (primary) and R111 (replication). The development images share source recordings with training; this is not independent-recording generalization.

| Labels | Head | Checkpoint | Misses | Duplicate extras | Other extras | Pair ≤5 px | Pair ≤10 px |
|---|---|---|---:|---:|---:|---:|---:|
| R116 | one2one | reference | 11 | 1 | 18 | 570/583 | 582/583 |
| R116 | one2one | candidate | 15 | 1 | 19 | 567/583 | 580/583 |
| R116 | one2many | reference | 9 | 1 | 38 | 576/583 | 582/583 |
| R116 | one2many | candidate | 9 | 2 | 40 | 566/583 | 582/583 |
| R111 | one2one | reference | 11 | 1 | 18 | 570/583 | 582/583 |
| R111 | one2one | candidate | 15 | 1 | 19 | 567/583 | 580/583 |
| R111 | one2many | reference | 9 | 1 | 38 | 576/583 | 582/583 |
| R111 | one2many | candidate | 9 | 2 | 40 | 566/583 | 582/583 |

Pair denominators include missed boxes and unavailable pairs. The [machine-readable summary](r121-seed47-descriptive-summary.json) gives exact gained/lost reference IDs, endpoint coverage/error summaries, pair outcomes, and the frozen input/reference and source identities.

## Interpretation

The candidate had four more misses in the one-to-one head and no net miss change in the one-to-many head. Both heads had more total extras and fewer complete pairs within 5 px. R116 and R111 agreed on these aggregate counts; this is a re-score of the same predictions, not a second independent run.

## Evidence boundary

Both final checkpoint hashes matched the archived receipts and backup manifests. Full native-stage and matching replay passed with zero additional forwards. The preserved evaluation used Python 3.12.16, Torch 2.10.0+cpu, and Ultralytics 8.4.182 on CPU. The summary records evaluation and checkpoint hashes; per-image predictions, decoded arrays, raw recovery files, source images and weights remain private.

This result neither changes the R121 pairing gate nor tests the R124 repair on T4. It does not estimate the causal effect of the label edits and does not support promotion.
