# R116: corrected TRAIN assignment transfer

## Decision

Keep the current architecture, QFL with beta=2, assignment rule and inference thresholds. This bounded current-state diagnostic found one one-known-corner assignment switch per checkpoint, with all selected one-known targets already assigned a positive box above IoU 0.50. It does not establish a trained detector improvement.

The coverage check changes the next research priority: none of these 19 one-known targets was thin (minimum side ≤ 12 px), although the corrected TRAIN source has 10 such fronts across 9 photographs. A separately frozen thin-front comparison is the next useful diagnostic before committing to a training comparison. The present small sample cannot falsify the hypothesis for those absent cases.

## Inputs and execution contract

All 142 TRAIN photos and the actual corrected 3998 label rows were hash-verified: 3397 two-known, 465 one-known and 136 zero-known fronts, including 13 empty photographs. The 137 originals came from the verified local corpus; the other 5 JPEGs were recovered from the pinned R44 capsule and individually verified against R113 staging hashes.

The preparer ran one native seed 46 augmentation pass over all 142 photos. It selected, before any prediction, the first full batch with an empty photograph and all three known-corner groups, plus the first all-nonempty batch with all three groups. No target in either batch was removed for the diagnostic. Native affine filtering was retained, source-row survivors and affine matrices were recorded, unknown corners could not become known, and the native flip observer required each row's known-corner count to be preserved.

| Batch | Native pass index | Image IDs | Retained targets | Zero / one / two known |
| --- | ---: | --- | ---: | --- |
| mixed | 1 | new_000018, old_000065, new_000101, new_000144 | 96 | 5 / 13 / 78 |
| nonempty | 0 | new_000030, old_000010, new_000069, new_000129 | 105 | 6 / 6 / 93 |

The 201 targets comprise 11 zero-known, 19 one-known and 171 two-known fronts. Both R113 final EMA checkpoints consume identical frozen FP32 tensors, shaped 4 × 3 × 736 × 1280, under native TRAIN mode including ordinary BatchNorm. The entire model state is restored between batches. This is a newly prescribed diagnostic pass: it does not reconstruct historical epoch 199 tensors, online weights, optimizer moments or gradients.

The declared final-epoch context is coherent with the R113 recipe: mosaic=0 and close_mosaic=0 throughout, so the transform settings do not switch across epochs. E2ELoss uses updates 199, one2one weight 0.9 and one2many weight 0.1. Its actual native call executes both PoseLoss26 branches and its native FP32 aggregation. Existing QFL with beta=2 replaces only each native classification BCE term in the established way.

Only one2one pair quality for exactly one post-augmentation known corner changes from mean(nonnegative CIoU, known-corner OKS) to nonnegative CIoU. All targets compete through native eligibility, top 7, conflicts, top 1 and quality normalization. Zero/two-known pair formulas remain native. The one2many branch remains entirely native, and its full captured assignment and loss are required exactly equal across conditions.

## Results

All 201 targets per role have exactly one positive in both conditions. The 11 zero-known and 171 two-known targets retain exactly the same positive anchors and quality targets. The numbers below describe assigned anchors; they are not inference recall or a new detection evaluation.

| Role / condition | One-known anchor switches | Assigned-box IoU mean / median | IoU>=0.50 | Mean q | Existing p>0.25 | p<q |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| candidate / native_pose | — | 0.868171 / 0.878710 | 19/19 | 0.931931 | 18/19 | 18/19 |
| candidate / single_corner_ciou | 1 | 0.870594 / 0.885155 | 19/19 | 0.869974 | 18/19 | 15/19 |
| reference / native_pose | — | 0.862105 / 0.860966 | 19/19 | 0.928954 | 19/19 | 18/19 |
| reference / single_corner_ciou | 1 | 0.866438 / 0.891629 | 19/19 | 0.865955 | 19/19 | 16/19 |

Candidate q falls for all 19 one-known targets; reference q falls for 18 and rises for 1. These changed targets do not change the already computed prediction scores. A reassigned anchor can have a different pre-existing score, but that is not a score improvement or deterioration caused by training.

### Exact changed source rows

- **candidate: `labels/train/new_000018.txt`, line 26** (retained target index 25, zero-based): A17813 → A17733; assigned-box IoU 0.839116 → 0.885155; q = 0.919433 → 0.885125; existing p = 0.480688 → 0.352018. Source-label hash and exact row tokens are in `summary.json`.
- **reference: `labels/train/new_000101.txt`, line 52** (retained target index 51, zero-based): A11608 → A11767; assigned-box IoU 0.860966 → 0.943288; q = 0.929702 → 0.943186; existing p = 0.436509 → 0.251355. Source-label hash and exact row tokens are in `summary.json`.

### Quality normalization and all native one2one losses

The target-score sum is shared across the batch. Even unchanged zero/two-known targets and background classification terms receive a changed common scale when q changes elsewhere. For QFL classification the final weighted scale is 0.9 × 0.5 × 4 / max(sum(q), 1). Native box CIoU and normalized L1 also consume target-score weights and that normalizer; keypoint/visibility/RLE losses use their native assignment, masks and normalization. The change affects assignment, classification targets and box weighting together.

| Role / batch | Native sum(q) | Alternative sum(q) | Native / alternative final classification scale |
| --- | ---: | ---: | --- |
| candidate / mixed | 89.565338 | 88.674286 | 0.02009706 / 0.02029901 |
| candidate / nonempty | 99.462814 | 99.176674 | 0.01809722 / 0.01814943 |
| reference / mixed | 89.849167 | 88.951218 | 0.02003357 / 0.02023581 |
| reference / nonempty | 98.306519 | 98.007477 | 0.01831008 / 0.01836595 |

The following vectors are native one2one losses including the batch multiplier 4 and the configured component gains, before the final 0.9 branch multiplier. `L1` is the `reg_max=1` native box auxiliary slot historically named dfl; it is not a distribution focal loss here.

| Role / batch / condition | Box CIoU | Keypoint | Visibility | Class QFL | Box L1 | RLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate / mixed / native_pose | 3.64698458 | 0.02510680 | 0.38054681 | 0.14908135 | 0.01199685 | 0.00000000 |
| candidate / mixed / single_corner_ciou | 3.61802530 | 0.02579193 | 0.37768564 | 0.14938693 | 0.01186960 | 0.00000000 |
| candidate / nonempty / native_pose | 2.82318783 | 0.02617089 | 0.25858530 | 0.11321869 | 0.01098691 | 0.00000000 |
| candidate / nonempty / single_corner_ciou | 2.82202482 | 0.02617089 | 0.25858530 | 0.11064380 | 0.01098159 | 0.00000000 |
| reference / mixed / native_pose | 3.45567632 | 0.02680363 | 0.35940883 | 0.10881270 | 0.01142397 | 0.00000000 |
| reference / mixed / single_corner_ciou | 3.40755677 | 0.02681769 | 0.36068428 | 0.10978562 | 0.01126285 | 0.00000000 |
| reference / nonempty / native_pose | 3.46286631 | 0.02551767 | 0.24570192 | 0.09765983 | 0.01307360 | 0.00000000 |
| reference / nonempty / single_corner_ciou | 3.46296000 | 0.02551767 | 0.24570192 | 0.09515102 | 0.01307308 | 0.00000000 |

The returned RLE scalars are zero. Both heads' raw sigma predictions are present. Native PoseLoss26 clamps the computed RLE scalar at zero; pre-clamp values were not recorded, so no cause is inferred from these zeros. No additional flow or model call was made.

## Geometry coverage blind spot

This is a post-outcome descriptive input-coverage audit, not a newly selected or executed model cohort.

| One-known set | Count | Minimum-side min / median / max (px) | Median area (px²) | Minimum side ≤ 12 px |
| --- | ---: | --- | ---: | ---: |
| All actual TRAIN source | 465 | 6.07 / 31.00 / 66.00 | 2668.00 | 10 |
| Selected source rows | 19 | 24.00 / 36.00 / 57.00 | 5191.68 | 0 |
| Selected transformed targets | 19 | 25.86 / 46.29 / 75.19 | 6120.07 | 0 |

The 19 selected targets were also one-known in the source labels. Of the 10 source-thin fronts below, 8 survived as one-known targets in the already traced augmentation pass and 2 were dropped. None was in a model-selected batch. Full normalized-label precision is retained in `geometry-coverage.json`; dimensions below are rounded to two decimals.

| Source image / line (one-based) | Original width × height (px) | Already traced native augmentation |
| --- | --- | --- |
| `new_000020` / 15 | 130.00 × 7.00 | Retained, one-known; batch 16, target index 14 |
| `new_000024` / 1 | 103.00 × 7.00 | Dropped; batch 31 |
| `new_000026` / 51 | 11.28 × 22.00 | Retained, one-known; batch 19, target index 50 |
| `new_000026` / 53 | 8.28 × 20.00 | Retained, one-known; batch 19, target index 52 |
| `new_000027` / 14 | 216.00 × 8.00 | Retained, one-known; batch 10, target index 13 |
| `new_000031` / 41 | 11.00 × 25.00 | Retained, one-known; batch 20, target index 40 |
| `new_000051` / 24 | 10.00 × 21.00 | Retained, one-known; batch 29, target index 22 |
| `new_000066` / 19 | 160.00 × 10.00 | Dropped; batch 29 |
| `new_000120` / 4 | 108.81 × 6.07 | Retained, one-known; batch 3, target index 3 |
| `new_000130` / 58 | 27.00 × 11.00 | Retained, one-known; batch 21, target index 57 |

The next thin-front diagnostic must be separately frozen before predictions and retain full competing targets, with both source-thin identity and actual post-augmentation geometry/visibility reported. Its image selection and augmentation context must not be chosen using the present prediction outcomes. No new notebook, extra forward or training run is included here.

## Execution and evidence

Execution used exactly 2 checkpoint loads, 4 detector forwards, 8 native E2ELoss calls, 16 PoseLoss26 calls and 16 native assignment calls. Backward calls, optimizer updates, EMA updates, new recognition evaluations and parameter sweeps were all zero. The measured loop took 19.71 seconds and peak process RSS was 1,274,896,384 bytes. Preparation took 13.71 seconds. These are diagnostic resource measurements, not camera throughput.

Each batch temporarily changed 378 native BatchNorm buffers; all parameters, persistent/nonpersistent buffers, modes, flags, RNG and head caches were restored. Before/after complete model hashes match for all four passes. One2many captured inputs, assignment and losses match exactly across conditions; zero/two-known pair-quality formulas match exactly.

`manifest.json` describes a deterministic capsule wrapped into nine files, each ≤ 8 MiB. It contains all 442 retained scientific array references as 166 unique content-addressed tensors, plus input provenance, actual augmentation trace, source, frozen protocols, results and the preserved preexecution-v1 record. The only preexecution revision replaced NumPy display aggregation with the native E2ELoss call and clarified call counters; no cohort, predictions or treatment changed. The two selected input batches and every original result NPZ can be reconstructed byte-for-byte from the pool and map. No checkpoint or duplicate full capsule is included in Git. `capsule-verification.json` records successful hash-exact reconstruction of all ten original NPZ files from the wrapped parts, including both inputs; verification executed no model or assigner.

To verify the capsule and reconstruct every original NPZ in memory without model execution:

```bash
python scripts/restore_training_assignment_r116.py \
  --evidence docs/thesis/evidence/training-assignment-r116 \
  --output /tmp/r116-training-assignment-verified
```

Use the pinned NumPy 2.4.6 runtime for exact original ZIP-byte recovery. Add `--restore-arrays` to also write the ten original NPZ files. Existing differing outputs are preserved. The probe runner is frozen execution evidence; do not rerun it as a verification shortcut. The full protocol retains local source paths from preparation, and a new execution on another host requires an explicitly reviewed new input/protocol freeze.

A lower current loss or a better assigned box is not a measured detector improvement. TRAIN augmentation, TRAIN BatchNorm, training-data reuse, final EMA weights, small selected groups and the absent thin cases all limit the inference. The current evidence supports a narrow diagnostic follow-up, not immediate loss replacement or full retraining.
