# R120 complete thin-source diagnostic figures

These figures include all ten frozen source dispositions and all eight retained thin targets for both checkpoints and both assignment conditions. They show the same unupdated TRAIN predictions used by the diagnostic; no recognition improvement is measured.

## Complete views

- [All figures in one PDF](thin-training-r120-diagnostics.pdf)
- [Source dispositions 1–5](source-dispositions-1.png)
- [Source dispositions 6–10](source-dispositions-2.png)
- [All eight candidate/reference assignment comparisons](all-eight-assignment-overview.png)

## Assigned-IoU comparison and individual figures

| Source | Candidate native → CIoU-only | Reference native → CIoU-only | Figure |
|---|---:|---:|---|
| new_000020/train-line15 | 0.7366 → 0.7897 | 0.8442 → 0.8442 | [Four-panel comparison](case-new_000020-line15.png) |
| new_000026/train-line51 | 0.7959 → 0.7959 | 0.7548 → 0.7548 | [Four-panel comparison](case-new_000026-line51.png) |
| new_000026/train-line53 | 0.6535 → 0.6535 | 0.6710 → 0.6710 | [Four-panel comparison](case-new_000026-line53.png) |
| new_000027/train-line14 | 0.8930 → 0.8930 | 0.8787 → 0.8787 | [Four-panel comparison](case-new_000027-line14.png) |
| new_000031/train-line41 | 0.8262 → 0.8262 | 0.7666 → 0.7666 | [Four-panel comparison](case-new_000031-line41.png) |
| new_000051/train-line24 | 0.8330 → 0.8330 | 0.7751 → 0.7751 | [Four-panel comparison](case-new_000051-line24.png) |
| new_000120/train-line4 | 0.8934 → 0.8934 | 0.8865 → 0.8865 | [Four-panel comparison](case-new_000120-line04.png) |
| new_000130/train-line58 | 0.6463 → 0.6463 | 0.7107 → 0.7107 | [Four-panel comparison](case-new_000130-line58.png) |

## Drawing contract

Original RGB images and saved normalized FP32 image tensors supply the pixels directly. Nearest-neighbor display interpolation preserves the appearance of the archived pixels. Crop windows use absolute pixel coordinates, with y increasing downward. Each retained source uses the same crop window across candidate/reference and native/alternative panels.

Green marks the GT box and known GT keypoints. Blue marks the native selected box; orange marks the CIoU-only selected box. Crosses mark selected anchor centers. Unknown keypoints are omitted. Selected boxes, anchors, scores, target qualities and IoUs are checked against hash-bound saved arrays before drawing. Unchanged, favorable and adverse cases are all included.

The dropped new_000024/train-line1 source belongs to unselected batch31. Its final augmented pixels were not archived, so its right-hand panel is explicitly geometry-only: the saved affine box lies entirely above y=0 and clips to zero height. It is not a reconstructed photograph. The dropped new_000066/train-line19 source uses actual archived batch29 pixels; its flip state is inferred from all retained GT boxes and checked against saved final coordinates. Neither dropped source is counted as a model false negative.

Displayed source lines are one-based; explicitly labeled row indices are zero-based. Geometric extents, full selected-box coordinates, raw/eligible maximum IoUs, flip checks, figure hashes and input bindings are available in [plot-data.json](plot-data.json) and [drawing-receipt.json](drawing-receipt.json).
