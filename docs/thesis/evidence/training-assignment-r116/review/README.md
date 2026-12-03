# Independent R116 TRAIN-array review

The saved-array review passed. It made no model, native assigner, backward or optimizer calls. The experiment supports a narrow assignment observation and a calibration caution; it does not yet support adopting the alternative or claiming better detection.

## What the arrays establish

Both checkpoints evaluated the same two prescribed, augmented batches from the corrected TRAIN dataset. The 201 retained targets include 11 with zero known corners, 19 with one, and 171 with two. Their source-to-postaugmentation known-corner counts were unchanged in this selected cohort. The second checkpoint is a paired control, not another 201 independent photographs or targets.

| One-known result | Candidate | Fresh control |
|---|---:|---:|
| Targets | 19 | 19 |
| Positive anchor changes | 1 | 1 |
| Targets with lower soft score target q | 19 | 18 |
| Targets with higher q | 0 | 1 |
| Mean q, native → CIoU-only | 0.931931 → 0.869974 | 0.928954 → 0.865955 |
| Selected positives with p > q, native → CIoU-only | 1 → 4 | 1 → 3 |
| Selected positives with p > 0.25, either condition | 18/19 | 19/19 |

The single candidate change is original TRAIN image `new_000018`, source label line 26: A17813 → A17733, assigned-box IoU 0.839116 → 0.885155, selected confidence 0.480688 → 0.352018. The control change is image `new_000101`, source line 52: A11608 → A11767, IoU 0.860966 → 0.943288, selected confidence 0.436509 → 0.251355. Source-line identities were checked through the recorded native augmentation row maps.

Every prediction tensor is fixed between conditions. A change in mean or selected positive confidence comes from selecting a different existing anchor; it is not an improved or degraded learned score. The p > 0.25 counts describe these TRAIN-mode selected positives and are not recall measurements after inference and suppression.

All zero- and two-known positive owners and q values remain exact between conditions in this sample. Full one2many input/output arrays and all six reported one2many loss components also remain exact. This parity is checked, not assumed merely because those formulas were left unchanged.

## Calibration and normalization caution

For the candidate, removing the one-corner OKS component changes only one positive identity while reducing all 19 one-known q targets. More selected positives now have p > q. For beta-two QFL with a fixed target, the own-logit derivative has the sign of p − q, so this change can increase downward score pressure on otherwise unchanged selected positives. No gradient or optimizer update was executed, and this sign observation does not predict the full model update.

The batch target sum also decreases. Consequently, unchanged classification terms in the one2one branch receive a larger common normalization multiplier: about 1.00% in the mixed candidate batch and 0.29% in its nonempty batch. Zero/two-known owners can remain exact while their normalized classification contribution changes. The audit separately reconstructs the QFL numerator, foreground/background contributions, denominator, and final 0.9 branch weighting so a scalar loss change is not mistaken for an isolated geometry improvement.

## Important coverage limit

All 19 selected one-known targets have a postaugmentation shorter side of at least 25.8636 pixels. The complete 465-target unaugmented one-known TRAIN inventory contains ten with shorter side at most 12 pixels. The existing selection therefore does not cover that thin-fragment regime. It also changes both data and normalization mode relative to the earlier development-image EVAL diagnostic, so the smaller anchor-change count cannot be attributed to BatchNorm alone.

A separately frozen, prediction-independent thin-front TRAIN screen would answer a more relevant next question before retraining. It should retain full image competitors and report both original thin-source identity and postaugmentation geometry/visibility. No additional execution is authorized by this review.

## Verification

The reviewer validates 442 array references and 166 unique tensor identities against the lossless capsule map, all 142 source image and label hashes, the corrected 3,998-target census, and the first-qualifying-batch selection rule. It reconstructs native target packing, anchor lattices, raw-box/keypoint decoding, sparse CIoU/OKS quality arithmetic, retained-mask q normalization, and all 804 one2one positive records across the two roles and conditions.

The first five native loss components—box CIoU, keypoint location, keypoint visibility, beta-two QFL classification, and normalized box L1—are independently reconstructed from retained arrays. The native E2E FP32 weighted aggregation is exact. Maximum absolute differences are 2.98e−7 for normalized q and 2.39e−6 for a loss component, within the stated 2e−6 absolute plus 2e−5 relative tolerances. Scalar assigned-box IoUs match exactly, and the largest summary-mean difference is 2.22e−16.

The RLE components were recorded as zero after the native clamp. Their raw sigma tensors are retained, but the learned flow's pre-clamp values were not recorded; this audit does not reconstruct them or infer why the clamped values are zero. Model-state restoration is checked through the saved before/after hashes and original runner assertions, without loading another model. Recorded top-k sets are rank-checked; the retained final masks define this arithmetic audit, without another native assigner call.

## Portable rerun

First restore the exact ten original NPZ files using `scripts/restore_training_assignment_r116.py --restore-arrays`. Then run:

```bash
python scripts/review_training_assignment_arrays_r116.py \
  --evidence /path/to/restored-r116-evidence \
  --dataset-root /path/to/corrected-r113-train-dataset \
  --output /path/to/new-independent-review
```

The dataset directory must contain `images/train` and `labels/train` matching the frozen input hashes. The reviewer also supports the original experiment working directory. Source metadata's historical absolute paths are not required; the explicit dataset directory is used. The reviewer imports NumPy/Pillow and blocks Torch and Ultralytics imports.

`saved-array-review.json` retains input hashes, exact counts, group comparisons, changed source identities, component arithmetic and explicit limits. It accompanies the separate capsule restoration receipt and the original native execution receipt; it does not replace them.
