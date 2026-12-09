# R127: completed Colab rotation comparison

Seed 47, 200 epochs per arm. The control used ±5° added rotation and the candidate used 0°. Both used the same 142 training images and corrected labels, 7,200 batches, 28,400 image presentations, and 463 optimizer updates. The pairing audit matched source image order, source labels, and recorded non-rotation choices. Different augmented pixels and transformed labels are expected under the rotation intervention.

## Frozen development results

Same 20 original-view images per model, FP32, 40 forwards total. Both heads and both frozen label references reuse those forwards. The final EMA checkpoints and operating points were fixed before scoring. R116 is primary; R111 is the replication reference. Both references gave the same aggregate counts below.

| Head | Rotation | Misses | Duplicate extras | Other extras | Total extras | Both corners within 5 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One-to-one (primary) | ±5° | 9 | 1 | 25 | 26 | 570 / 583 |
| One-to-one (primary) | 0° | 7 | 1 | 18 | 19 | 570 / 583 |
| One-to-many | ±5° | 8 | 2 | 36 | 38 | 571 / 583 |
| One-to-many | 0° | 8 | 3 | 39 | 42 | 569 / 583 |

The primary head gained four matched identities and lost two. Its within-5-pixel pair count tied (seven gains and seven losses); one pair became unavailable and within-10-pixel pairs fell from 582 to 581. The secondary head had the same number of misses but more extras. This is evidence for the primary operating point on these development frames, not unseen-recording generalization or automatic model promotion. Training and development share source recordings.

## Evidence

- [Public diagnostics ZIP](./r127-diagnostics-public.zip), SHA-256 `7483662c8dcc9d83435d092e538fe9b79e2104fbc424017584908cff670acc41`.
- Includes the pairing audit, evaluation summary (both heads and references), staging manifest, and six receipts. Four runtime-path fields per receipt are omitted; the manifest retains source and published member hashes. This is a metadata review bundle, not a standalone model replay.
- Both final Drive backups were checked against all six manifest hashes; evaluation model hashes match their final checkpoints. Weights, raw prediction arrays, and complete replay evidence remain private. No images or raw recovery records are published here.
- Evaluation source: `9f5b535444fd304b5c6b356abf3edd4c76848e0f`. Preparation: #205.
