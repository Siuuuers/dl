# Training ownership correction and paired comparison

3 December 2026, Asia/Hong_Kong.

**Completed return:** [R114](../training-label-return-r114/README.md) independently verifies the full training, both final checkpoints, all returned outputs and the remaining failure mechanisms. This directory preserves the earlier preparation evidence. Its statements about work not yet executed describe that preparation stage.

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
- [Saved-output scoring integration check](scoring-check.json), reproducing all four complete R111 measurements through the new runner without model inference.
- [Independent runner and notebook review](independent-runner-review.md).
- [CPU prefix and targeted augmentation checks](validation.json), [their executed checker](check_consumed_treatment.py), and [published source/notebook validation](publication-validation.json).
- [Final delivery checks and remaining execution limits](delivery-checks.json).

Both arms use the same supplied epoch-173 checkpoint, the unchanged 200-epoch R104 recipe, beta-two QFL and native normalization. Budget 7200 batches, 28400 image presentations and 463 updates per arm. Estimated T4 training time is 105–120 minutes per arm, approximately 3.5–4 hours for the pair before setup and evaluation. The new final models are evaluated against the common R111 666-front development reference. Native training validation continues to use its common supplied664 monitor.

The trace checks identical initial model states, image order and actual augmented pixels. It checks exact class/box/keypoint tensor equality for all unaffected images and retains treatment-aware label hashes for both amended images. The return archive preserves both final models, actual staged labels, consumed traces, software/source identities and dense evaluation stages. No automatic model promotion is performed.

## Completed preparation checks

Both disposable CPU prefixes completed two training batches and two optimizer updates from identical parameter/buffer states. Their [control receipt](cpu-prefix-reference/receipt.json) and [candidate receipt](cpu-prefix-candidate/receipt.json) retain the actual loaders and execution. The [control trace](cpu-prefix-reference/consumed-batches.jsonl) and [candidate trace](cpu-prefix-candidate/consumed-batches.jsonl) preserve consumed inputs. Across this preparation there are four training batches, four backwards, four optimizer updates and eight image presentations, with no completed full-training epoch. These training-batch counters do not count internal construction/stride forwards.

Those prefix batches contain neither amended photograph. A separate targeted check therefore transforms both actual edited images under the shared seed 46 and full 1280 training recipe. All four augmentation-only samples preserve exact paired image tensors and the intended label differences, including 26 versus 25 rows in image 114. This is one bounded augmentation check, not proof about every possible future random draw. The full-run trace checks remain required. Negative checks reject altered pixels, image order, batch count and unaffected-image labels.

The [published execution source](source-publication.json) is `c9390e0f4f03ec1fce69006091f5bdade5ac085f`. Its tree exactly matches the locally tested source. The [source check log](published-source-check.log) and notebook validation confirm the actual published pin and four syntax-valid, unexecuted code cells. Colab setup, the GPU resource prefix, full training and new recognition remain to be executed in the user's GPU runtime. No accuracy improvement is claimed by these preparation checks.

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
