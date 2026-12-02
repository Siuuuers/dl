# Training ownership correction and paired comparison

3 December 2026, Asia/Hong_Kong.

The completed annotation review resolves the two actual-TRAIN ownership questions. Its separate paired training experiment compares the original consumed labels with a two-file overlay. This package does not contain completed 200-epoch training or a new recognition result.

## Annotation evidence

- [Frozen overlay and identity mapping](../../../../data/reviews/training-fronts-2026-12-03-r113/manifest.json).
- [Complete 142-image training inventory](training-inventory.json), with original and candidate label hashes.
- [Export audit](annotation-audit.json), including exact counts and retained corner tokens.
- [Independent annotation and native-loader review](independent-label-audit.md), its [machine-readable result](independent-label-audit.json) and [executed audit source](independent-label-audit.py).
- [Exact historical input recovery](input-recovery.json), including the archived labels, image hashes and original training traces.
- Original consumed labels for [image 41](original-labels/new_000041.txt) and [image 114](original-labels/new_000114.txt).
- [Original pixels and before/after overlays](training-ownership-review.png).
- [Reproducible export script](../../../../scripts/review_training_ownership_r113.py).

The candidate retains 142 photographs, 3998 fronts, 7259 known corners, 3397 complete fronts and 13 empty images. Exactly two label files change. The 140 other files and all unamended rows are preserved. Image 41's nominal xmax is 720 pixels. Image 114's old R007 belongs to old R008, whose nominal xmin becomes 595 pixels. These are human-adjudicated ownership and native-pixel extent decisions, with disclosed blurred boundaries and no model-selected coordinates.

## Training protocol and delivery

- [Frozen protocol](protocol.json).
- [Runner](../../../../scripts/run_training_labels_r113.py).
- [Notebook generator](../../../../scripts/build_training_labels_r113_notebook.py).
- [Notebook](../../../../notebooks/baomai_training_labels_r113.ipynb).
- [Research rationale, controls and interpretation](../../research-training-labels-r113.md).

Both arms use the same supplied epoch-173 checkpoint, the unchanged 200-epoch R104 recipe, beta-two QFL and native normalization. Budget 7200 batches, 28400 image presentations and 463 updates per arm. Estimated T4 training time is 105–120 minutes per arm, approximately 3.5–4 hours for the pair before setup and evaluation. The new final models are evaluated against the common R111 666-front development reference. Native training validation continues to use its common supplied664 monitor.

The trace checks identical initial model states, image order and actual augmented pixels. It checks exact class/box/keypoint tensor equality for all unaffected images and retains treatment-aware label hashes for both amended images. The return archive preserves both final models, actual staged labels, consumed traces, software/source identities and dense evaluation stages. No automatic model promotion is performed.

## Export reproduction

Recover the 142 archived reference-arm training label files and exact staging JSON from the R104 return, then supply the two hash-matched original photographs. Use a fresh checkout/output location if preserving an existing release. The helper refuses source bytes with different hashes.

```bash
python scripts/review_training_ownership_r113.py \
  --repo /absolute/path/to/dl \
  --staging /absolute/path/to/r104/staging.json \
  --train-labels /absolute/path/to/r104/train-labels \
  --images /absolute/path/to/original-images
```

The annotation export itself performs no model forward, optimizer update or recognition evaluation. An initial preparation run exposed a bytes-to-Decimal conversion error in the count helper, corrected before the successful audit. A first review figure had overlapping captions, corrected and visually rechecked. Neither preparation correction changed the frozen annotation values.
