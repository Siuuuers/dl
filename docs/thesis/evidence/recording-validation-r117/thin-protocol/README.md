# Prospective thin-front TRAIN assignment study

**Status: design prepared; no new detector forward, assignment call, or training has run.** The files in this directory fix the cohort, saved-input identities, comparison, reporting, and execution budget. The future execution runner and regenerated full batch files still need their own source/file hash freeze before any model is loaded. This is a mechanism study on TRAIN data. The user confirms that some TRAIN and development photographs share recordings, so the current split is not recording-disjoint. The individual memberships and extent of overlap remain unknown.

## Why this is the smallest useful follow-up

The previous TRAIN screen included 19 one-known-corner fronts, but none had a source minimum side of 12 pixels or less. The existing descriptive inventory identifies ten such source fronts across nine TRAIN photographs. Eight survive the already traced seed-46 augmentation pass. None of their batches was forwarded in the previous screen.

Those eight retained targets occupy **seven full native batches**, indexed 3, 10, 16, 19, 20, 21, and 29 in the saved pass. Keeping those batches intact preserves their real competitors, native per-image assignments, per-batch normalization, and TRAIN BatchNorm context. They contain 28 photographs and 907 retained targets: 26 zero-known, 112 one-known, and 769 two-known. The one-known group includes the eight primary thin targets and 104 other one-known controls. Two photographs, `new_000136` and `new_000131`, have empty source label files and supply native empty-image controls. No additional control batches are needed.

The complete design requires two checkpoint loads, 14 detector forwards, 28 native E2E loss calls and 56 native branch assignment calls. There are zero backward passes, optimizer updates, EMA updates, parameter sweeps, or recognition evaluations. The existing CPU runtime is adequate; a GPU notebook is unnecessary for this diagnostic. Roughly 70–90 seconds for the model loop is an estimate based on the previous four-forward result, not a measured outcome of this design.

## Frozen source cohort and augmentation accounting

| Source image / TRAIN line | Source width × height (px) | Saved pass batch | Retained target index (zero-based) | Disposition |
|---|---:|---:|---:|---|
| new_000020 / 15 | 130 × 7 | 16 | 14 | Retained, one known corner |
| new_000024 / 1 | 103 × 7 | 31 | — | Transformed entirely above the image |
| new_000026 / 51 | 11.28 × 22 | 19 | 50 | Retained, one known corner |
| new_000026 / 53 | 8.28 × 20 | 19 | 52 | Retained, one known corner |
| new_000027 / 14 | 216 × 8 | 10 | 13 | Retained, one known corner |
| new_000031 / 41 | 11 × 25 | 20 | 40 | Retained, one known corner |
| new_000051 / 24 | 10 × 21 | 29 | 22 | Retained, one known corner |
| new_000066 / 19 | 160 × 10 | 29 | — | Transformed entirely above the image |
| new_000120 / 4 | 108.81 × 6.07 | 3 | 3 | Retained, one known corner |
| new_000130 / 58 | 27 × 11 | 21 | 57 | Retained, one known corner |

Membership depends on source geometry, not predictions. Rotation and scaling change the apparent box dimensions: the reconstructed minimum sides of the eight retained boxes span approximately 7.34–15.77 pixels. All eight remain in the primary analysis; a post-augmentation size filter must not silently discard the less favorable cases.

The cohort definition was chosen after the broad screen revealed its coverage gap. The new outcomes remain unobserved, but the broader research program is exploratory. Neither the ten-row census nor the eight-row retained analysis is an independently sampled validation population.

## What the two dropped boxes tell us

The saved native audit directly records that both boxes were removed and that their sole known corner became unavailable. An independent NumPy reconstruction from the frozen source labels and affine matrices explains why:

| Source target | Reconstructed vertical box extent before clipping (px) | Clipped height | Known corner y (px) |
|---|---:|---:|---:|
| new_000024 / line 1 | −43.71 to −27.27 | 0 | −37.43 |
| new_000066 / line 19 | −25.96 to −6.51 | 0 | −11.41 |

Both transformed boxes lie entirely above the image. They fail the native candidate filter because no visible box height remains. This is evidence of an expected geometric crop, not evidence that an overly strict filter discarded an in-frame thin front. Relaxing the filter would not recover a visible target in either example.

The reconstruction matches **all retained-source masks and all corner-visibility values for 363 source labels across the nine relevant images**, including 359 retained labels. It does not call Ultralytics, Torch, an augmentation loader, a detector, or an assigner. The coordinate extents are independently reconstructed values; they were not separately saved by the original native observation hook.

The pinned TRAIN transform applies its saved affine matrix directly to the 1280 × 720 image and targets a 1280 × 736 output. It has no LetterBox stage before the affine transform. Adding an assumed eight-pixel top pad would produce the wrong reconstruction. The audit checks the pinned native source hashes for this contract.

This single augmentation realization cannot establish how often thin fronts disappear during 200 epochs or whether a different augmentation policy would improve training. Those would require a separate, explicitly designed exposure study. Batch 31, which contains only the first dropped primary target, needs no forward for the proposed assignment question. Batch 29 stays in the study because it also contains retained `new_000051/line24`.

## One controlled intervention

Use the same two final checkpoints, corrected TRAIN labels, native FP32 TRAIN mode, existing beta-2 QFL, native E2E criterion, and final branch weights as the preceding screen. Each full batch starts from its checkpoint's original state; restore parameters, buffers, module modes, gradient flags, RNG, and head caches exactly afterward.

For each checkpoint/batch, make one forward and evaluate two assignment conditions on its shared predictions:

1. Native pose quality.
2. Replace pair quality with nonnegative CIoU **only for one2one targets having exactly one known corner after augmentation**. Recompute all native candidate competition, top-k selection, conflict resolution, final assignment and quality normalization.

All zero/two-known pair formulas and the complete one2many branch remain native. Every image and target remains present. Keeping a formula unchanged does not guarantee unchanged target ownership or normalized loss, so those collateral effects must be reported rather than assumed away.

## Readout and decision

Publish all eight primary rows for each role: source ID, retained target ID, native center-eligibility count, best IoU among all raw boxes, best IoU separately among native-eligible boxes, assigned anchor, assigned IoU, preexisting score, pair quality and final target quality. Report gains, ties, losses and changes across IoU 0.50, with unassigned targets retained explicitly. The existing score 0.25 threshold is only a descriptive marker; these are unupdated TRAIN outputs, not newly measured final detections.

Also report all 899 other targets, the two empty photographs, each batch's normalization denominator and native loss vector. Require exact equality of one2many assignment arrays and losses between conditions. Verify all model state restoration and capture every call count.

A higher assigned IoU on an already adequate target shows a geometric preference. A newly selected box with IoU at least 0.50 identifies a possible assignment mechanism. Neither demonstrates fewer misses after training. If the selected anchor carries a much lower existing score, that remains part of the result. If no raw box has IoU at least 0.50, changing pair quality cannot manufacture suitable geometry in that fixed forward. If suitable raw boxes exist but all fail the native center-eligibility gate, this intervention cannot assign them because that gate stays fixed. Report these two limitations separately.

No automatic model promotion is specified. An unchanged or adverse eight-target result supplies no positive evidence for this intervention in this prescribed cohort. A favorable result justifies reviewing whether a later gradient diagnostic or trained comparison is worthwhile, with the recording split addressed separately.

## Before execution

The original pass saved per-array hashes for all 36 batches but tensor files only for its two earlier selected batches. A preparation pass must regenerate the existing augmentation realization without loading a model, check all 142 source image/label hashes and all 36 batch identities/tensor hashes against the saved record, and save the seven chosen full tensors. Any mismatch stops the study; do not choose a new seed or substitute an image.

After reviewing the dedicated runner, freeze its source hash, native environment/source inventory and regenerated file hashes. Only then run the prescribed 14 forwards. `protocol.json` and `freeze.json` deliberately distinguish this design freeze from that future execution-ready freeze.

Files: `protocol.json` contains the complete cohort and expected tensor identities; `augmentation-audit.json` contains the geometric reconstruction; `prepare_thin_protocol.py` reproduces this preparation without model calls; `freeze.json` binds these preparation artifacts.

The preparer accepts explicit `--repo`, `--source` and `--output` paths. The source directory must contain the restored R116 metadata and its staged dataset. Native source file paths inside the historical protocol remain pinned to the original runtime; this preparer verifies those files against their recorded hashes. It does not silently relocate or substitute a different installed library.
